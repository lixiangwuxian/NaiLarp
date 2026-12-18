//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`HOIST`]: a `dx.op.createHandleFromHeap` of a uniform index, its
//!   `dx.op.annotateHandle`, and the pure instructions that cannot trap
//!   its index is made from move up to a block that dominates them: out of
//!   a loop whose blocks do not make the index, or to the nearest common
//!   dominator of the blocks that make the same handle, where [`REUSE`]
//!   makes the copies one. A handle is made, not read: making it on paths
//!   that never use it reads and writes nothing.
//! - [`LICM`]: an instruction of a natural loop whose operands are all
//!   computed before the loop is computed once, in a block run just before
//!   the loop's header (a new one on the edge into the loop when the block
//!   before it branches elsewhere too). From a block that not every entry
//!   into the loop runs, only what cannot fault and gives the same value
//!   wherever it runs leaves: arithmetic but division by a value that may
//!   be 0 (or -1, signed), constant-buffer rows at a constant row a
//!   constant buffer can hold, reads of a constant table at constant
//!   indices inside it. A read of memory leaves only a block every entry
//!   into the loop runs, and only a loop that writes nothing.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

mod guarded_facts;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, heap_view_slot,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Loop-invariant instructions computed once, before their natural loop.
pub const LICM: u32 = 256;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Uniform heap handles, and the pure instructions their index is made
/// from, made once in a block above the loops and branches that use them.
pub const HOIST: u32 = 128;
/// Backward demand propagation of dominating branch/select/conjunction facts (opt-in).
pub const GUARDED: u32 = 512;
/// The passes over the module (including opt-in [`HOIST`], [`LICM`] and [`GUARDED`]).
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | HOIST | LICM | GUARDED;
/// The passes enabled by default (everything except opt-in [`HOIST`], [`LICM`] and [`GUARDED`]).
pub const DEFAULT: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | FIRST;
/// Every recognized pass bit, including opt-in [`HOIST`], [`LICM`] and [`GUARDED`].
pub const ALL: u32 = MODULE | FIRST;

/// Static IEEE-754 properties of an `f32` SSA value for bit-exact
/// `v_mul_legacy_f32` select folding.
#[derive(Clone, Copy, Default)]
struct FloatNonNeg {
    /// `Some(e)` proves the value is strictly finite (never `±Inf` or `NaN`)
    /// with `|v| <= 2^e`.
    bound: Option<f32>,
    /// Proves the IEEE-754 sign bit is `0` for every non-NaN outcome (never
    /// `-0.0`, never negative, and never a negative subnormal that flushes to
    /// `-0.0` under FTZ).
    nonneg_zero: bool,
    /// Proves the value is finite in `[0, 1]`, allowing either sign of zero.
    /// This suffices for `1 - v`, but not for dropping a zero guard on `v`.
    unit_interval: bool,
}

/// A bounded proof over one SSA root. Reserve the conservative answer
/// before descending so a back edge cannot prove its own premise. Entries
/// live only for this walk: simplification can change an instruction in place.
struct ProofMemo<T, const N: usize> {
    entries: [(u32, T); N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> ProofMemo<T, N> {
    fn new() -> Self {
        Self { entries: [(0, T::default()); N], len: 0 }
    }

    fn prove(&mut self, id: u32, visit: impl FnOnce(&mut Self) -> T) -> T {
        if let Some((_, answer)) = self.entries[..self.len].iter().find(|(i, _)| *i == id) {
            return *answer;
        }
        let slot = self.len;
        if slot == N {
            return T::default();
        }
        self.entries[slot].0 = id;
        self.len += 1;
        let answer = visit(self);
        self.entries[slot].1 = answer;
        answer
    }
}

/// [`Module::heap_index_kinds`]: the index of a heap handle that is not marked non-uniform.
const UNIFORM_INDEX: u8 = 1;
/// [`Module::heap_index_kinds`]: the index of a heap handle marked non-uniform.
const NON_UNIFORM_INDEX: u8 = 2;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// Native 16-bit types (`half` / `i16`).
    pub native_16bit: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = canonical_cmp(*p, *a, *b);
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Handle category for guarded same-BB `rawBufferLoad.i32(mask=1)` coalescing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceHandle {
    /// Host-managed fixed raw tables (`t252`, `t253`, `t255`): non-straddling
    /// and host-immutable across shader stores/barriers.
    HostTable,
    /// `SLOT_MEMORY` (`t254`, 64 KiB pages) or direct `heap_view_slot()`:
    /// coalesce strictly inside one 16B-aligned granule, flushed on writes.
    AlignedGranule16,
    /// Contiguous single-resource raw SRV: generic heap raw SRV (`props0 == 11`,
    /// `sampler == false`) or root raw SRV (`t0..t31`, `class == 0`, `props0 == 11`).
    /// D3D12 raw buffer loads perform per-dword OOB zeroing; flushed on writes.
    RawSrv,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Per block: its immediate dominator (the entry's own; `usize::MAX`
    /// for a block not reached).
    idom: Vec<usize>,
    /// Depth in the dominator tree (entry = 0).
    depth: Vec<u32>,
}

impl Tree {
    #[inline]
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.idom[a] == usize::MAX || self.idom[b] == usize::MAX {
            return false;
        }
        let da = self.depth[a];
        while self.depth[b] > da {
            b = self.idom[b];
        }
        a == b
    }

    #[inline]
    fn lca(&self, mut a: usize, mut b: usize) -> usize {
        while self.depth[a] > self.depth[b] {
            a = self.idom[a];
        }
        while self.depth[b] > self.depth[a] {
            b = self.idom[b];
        }
        while a != b {
            a = self.idom[a];
            b = self.idom[b];
        }
        a
    }
}

/// Whether block `a` dominates block `b` (both reached; see [`Tree::idom`]).
pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    loop {
        if b == a {
            return true;
        }
        if b == 0 {
            return false;
        }
        let d = idom[b];
        if d == b || d == usize::MAX {
            return false;
        }
        b = d;
    }
}

/// [`HOIST`]: the shape of a handle and of the instructions its index is
/// made from, so that copies in different blocks compare equal. A value
/// [`Module::hoistable_index`] does not look through stays itself
/// ([`HandleSig::Inst`]).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum HandleSig {
    Global(u32),
    Func(u32),
    Int(u32, u64),
    Const(u32),
    Inst(u32),
    Bin(u8, Ty, Box<HandleSig>, Box<HandleSig>),
    Cast(u8, Ty, Box<HandleSig>),
    Extract(Box<HandleSig>, u32),
    Call(u32, Vec<HandleSig>),
}

impl HandleSig {
    fn nodes(&self) -> usize {
        match self {
            Self::Bin(_, _, a, b) => 1 + a.nodes() + b.nodes(),
            Self::Cast(_, _, a) | Self::Extract(a, _) => 1 + a.nodes(),
            Self::Call(_, args) => 1 + args.iter().map(Self::nodes).sum::<usize>(),
            _ => 1,
        }
    }
}

/// Canonical `(pred, a, b)` for comparison equivalence: symmetric predicates
/// order operands `a <= b`, and greater-than predicates flip to less-than by
/// swapping `(a, b)`. Preserves IEEE-754 NaN semantics for every float
/// predicate (ordered stays ordered, unordered stays unordered).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ
        | pred::NE
        | pred::OEQ
        | pred::UEQ
        | pred::ONE
        | pred::UNE
        | pred::ORD
        | pred::UNO => {
            if b < a {
                (p, b, a)
            } else {
                (p, a, b)
            }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// A natural loop: its header and the blocks that reach a back edge to it
/// without passing it.
struct NaturalLoop {
    header: usize,
    in_loop: Vec<bool>,
    size: usize,
}

/// [`LICM`]: the cheap instructions (neither calls nor loads) moved out of
/// one loop at most: each holds a register for the whole loop.
const LICM_CHEAP: usize = 32;

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        pred::SLT => pred::SGE,
        _ => {
            debug_assert!(false, "unexpected icmp predicate {p}");
            pred::SGE
        }
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer, resize a resource, or change
        // a thread's own lane index within its wave.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy")
                || name.starts_with("getDimensions")
                || name == "waveGetLaneIndex" =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

/// [`LICM`]: whether a call with an effect may end the lane's run, so that
/// what follows it is not run on every entry into its loop: a discard, and
/// any call but a barrier, an output or a store to a resource.
fn may_end_lane(f: &Func) -> bool {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    !(name == "barrier"
        || name.starts_with("storeOutput")
        || name.starts_with("storeVertexOutput")
        || name.starts_with("storePrimitiveOutput")
        || matches!(name, "emitIndices" | "setMeshOutputCounts" | "emitStream" | "cutStream")
        || name.starts_with("bufferStore")
        || name.starts_with("rawBufferStore")
        || name.starts_with("textureStore")
        || name.starts_with("atomicBinOp")
        || name.starts_with("atomicCompareExchange"))
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let mut effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DEAD | HOIST | LICM | GUARDED) != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | HOIST | LICM | GUARDED) != 0 {
            let effects = effects.as_mut().expect("effects computed");
            let merging = passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0;
            // [`LICM`]: per loop header, the cheap instructions moved out of
            // it so far; `licm_loops` becomes `false` once no natural loop is
            // left unless `prune` removes an edge in a later round.
            let mut licm_loops = passes & LICM != 0;
            let mut licm_cheap = FxHashMap::<usize, usize>::default();
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), a branch
            // that goes one way leaves blocks with one way in, and a value
            // moved out of a loop meets its copies before the loop.
            // Rebuild after pruning, CFG simplification or a new loop preheader.
            let mut tree = None;
            for _ in 0..8 {
                // Handles first: the copies lifted to one block are one
                // value for this round's [`REUSE`].
                let mut changed = passes & HOIST != 0 && self.hoist_handles();
                if passes & FOLD != 0 {
                    changed |= self.factor_select_i1();
                }
                if passes & REUSE != 0 {
                    changed |= self.eliminate_uniform_wave_read_first(effects);
                }
                if merging {
                    changed |= self.merge(passes, effects, &mut tree);
                }
                if passes & REUSE != 0 {
                    let old_blocks = self.blocks.len();
                    changed |= self.licm_reuse(passes, effects);
                    if self.blocks.len() != old_blocks {
                        tree = None;
                    }
                }
                if passes & (FIXED | REUSE) == (FIXED | REUSE) {
                    changed |= self.hoist_host_tables(effects);
                }
                if passes & LOADS != 0 {
                    changed |= self.hoist_base_chain_umin();
                    changed |= self.coalesce_raw_loads(effects);
                    changed |= self.coalesce_raw_stores(effects);
                }
                let mut reached = None;
                if passes & FOLD != 0 {
                    changed |= self.rewrite_int_fabs(effects);
                    changed |= self.retype_float_phis();
                }
                if passes & GUARDED != 0 {
                    changed |= self.simplify_guarded_uses();
                }
                if passes & FOLD != 0 {
                    let pruned = self.prune();
                    if pruned && passes & LICM != 0 {
                        licm_loops = true;
                    }
                    changed |= pruned;
                    if changed {
                        dead_clean = false;
                    }
                    if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg` and dead
                        // VGPR `bitcast float -> i32` writes do not mask
                        // zero-sign-insensitive `legacy_mul` selects.
                        reached = Some(self.drop_dead_insts(effects));
                        dead_clean = true;
                        if passes & LOADS != 0 && self.narrow_dead_raw_loads() {
                            changed = true;
                            dead_clean = false;
                            reached = None;
                        }
                    }
                    if self.simplify_legacy_mul() {
                        changed = true;
                        dead_clean = false;
                        reached = None;
                    }
                    // Automatic `fmul`+`fadd`/`fsub` -> `FMad` contraction is
                    // intentionally disabled: separate guest multiply + add/sub
                    // must keep IEEE two-step rounding (explicit guest FMA
                    // instructions still lower directly to `FMad`).
                    let simplified = self.simplify_cfg(reached)
                        || self.merge_same_cond_diamonds(effects);
                    if simplified {
                        dead_clean = false;
                    }
                    if pruned || simplified {
                        tree = None;
                    }
                    changed |= simplified;
                } else if changed {
                    dead_clean = false;
                }
                // Moving an instruction leaves what is dead as it was.
                if licm_loops {
                    let old_blocks = self.blocks.len();
                    match self.licm(effects, &mut licm_cheap) {
                        Some(moved) => {
                            if self.blocks.len() != old_blocks {
                                tree = None;
                            }
                            changed |= moved;
                        }
                        None => licm_loops = false,
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & REUSE != 0 {
            self.sink_pure_inputs();
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let effects = effects.as_deref().expect("effects computed");
                self.drop_dead_insts(effects);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
        if passes & LOADS != 0 {
            self.upgrade_raw_load_align();
        }
    }

    /// Last instruction id emitted into `block.body`, if any.
    pub(crate) fn last_body_inst(&self, block: usize) -> Option<u32> {
        self.blocks.get(block)?.body.last().copied()
    }

    /// Removes redundant post-load group barriers emitted by Wave64-emulated
    /// `exchange_halves` / `exchange_halves_pair` / `v_readlane_b32` sites when
    /// disjoint LDS exchange slots guarantee no barrier-free CFG path reaches any
    /// subsequent store to the same slot(s).
    ///
    /// Only **permanent** barriers (all `dx.op.barrier` calls NOT in `candidates`)
    /// act as walls, so removing any subset of safe candidates is order-independent
    /// and cannot introduce a WAR race on any exchange slot.
    pub(crate) fn prune_exchange_post_barriers(
        &mut self,
        slot_stores: &[(usize, u32)],
        candidates: &[(Vec<usize>, usize, u32)],
    ) -> usize {
        if candidates.is_empty() || self.blocks.is_empty() {
            return 0;
        }
        let Some(barrier_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.barrier")
            .map(|i| i as u32)
        else {
            return 0;
        };
        let n_insts = self.insts.len();
        let mut is_cand = vec![false; n_insts];
        for &(_, _, bid) in candidates {
            if (bid as usize) < n_insts {
                is_cand[bid as usize] = true;
            }
        }
        let mut is_perm_barrier = vec![false; n_insts];
        for (id, inst) in self.insts.iter().enumerate() {
            if !is_cand[id] && matches!(inst.op, Op::Call(f, _) if f == barrier_fn) {
                is_perm_barrier[id] = true;
            }
        }
        let max_slot = slot_stores
            .iter()
            .map(|&(s, _)| s)
            .chain(candidates.iter().flat_map(|(ss, _, _)| ss.iter().copied()))
            .max()
            .unwrap_or(0);
        let mut stores_by_slot: Vec<Vec<u32>> = vec![Vec::new(); max_slot + 1];
        for &(slot, sid) in slot_stores {
            stores_by_slot[slot].push(sid);
        }

        let mut is_target_store = vec![false; n_insts];
        let mut to_remove = vec![false; n_insts];
        let mut removed = 0usize;
        let mut visited = vec![false; self.blocks.len()];
        let mut queue = std::collections::VecDeque::new();

        let push_succs = |term: Option<Term>,
                          visited: &mut [bool],
                          queue: &mut std::collections::VecDeque<usize>| {
            match term {
                Some(Term::Br(t)) => {
                    if !visited[t] {
                        visited[t] = true;
                        queue.push_back(t);
                    }
                }
                Some(Term::CondBr(_, t, f)) => {
                    if !visited[t] {
                        visited[t] = true;
                        queue.push_back(t);
                    }
                    if !visited[f] {
                        visited[f] = true;
                        queue.push_back(f);
                    }
                }
                Some(Term::Ret) | None => {}
            }
        };

        for (slots, bb, bid) in candidates {
            if slots.is_empty() || *bb >= self.blocks.len() {
                continue;
            }
            let Some(pos) = self.blocks[*bb].body.iter().position(|&x| x == *bid) else {
                continue;
            };
            for &s in slots {
                for &sid in &stores_by_slot[s] {
                    if (sid as usize) < n_insts {
                        is_target_store[sid as usize] = true;
                    }
                }
            }

            let mut reachable = false;
            let mut hit_wall = false;
            for &id in &self.blocks[*bb].body[pos + 1..] {
                if is_target_store[id as usize] {
                    reachable = true;
                    break;
                }
                if is_perm_barrier[id as usize] {
                    hit_wall = true;
                    break;
                }
            }
            if !reachable && !hit_wall {
                visited.fill(false);
                queue.clear();
                // Do NOT mark `*bb` visited yet: a self-loop back to `*bb` must scan
                // from index 0 to catch stores preceding `*bid` in `*bb`.
                push_succs(self.blocks[*bb].term, &mut visited, &mut queue);
                'bfs: while let Some(cur) = queue.pop_front() {
                    let mut wall = false;
                    for &id in &self.blocks[cur].body {
                        if is_target_store[id as usize] {
                            reachable = true;
                            break 'bfs;
                        }
                        if is_perm_barrier[id as usize] {
                            wall = true;
                            break;
                        }
                    }
                    if !wall {
                        push_succs(self.blocks[cur].term, &mut visited, &mut queue);
                    }
                }
            }

            for &s in slots {
                for &sid in &stores_by_slot[s] {
                    if (sid as usize) < n_insts {
                        is_target_store[sid as usize] = false;
                    }
                }
            }
            if !reachable {
                to_remove[*bid as usize] = true;
                removed += 1;
            }
        }

        if removed > 0 {
            for blk in &mut self.blocks {
                blk.body.retain(|&id| !to_remove[id as usize]);
            }
        }
        removed
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        let mut depth = vec![0u32; n];
        for &b in &order[1..] {
            let p = idom[b];
            children[p].push(b);
            depth[b] = depth[p] + 1;
        }
        Tree {
            order,
            children,
            preds,
            idom,
            depth,
        }
    }

    /// For each block `b`, whether a `dx.op.discard` instruction in some
    /// block can execute along a CFG path reaching the entry of `b`.
    fn discard_reaches_entry(&self, discard_fn: Option<u32>) -> Vec<bool> {
        let n = self.blocks.len();
        let mut reaches = vec![false; n];
        let Some(dfn) = discard_fn else {
            return reaches;
        };
        let mut queue = std::collections::VecDeque::new();
        for blk in &self.blocks {
            let has_discard = blk
                .body
                .iter()
                .any(|&i| matches!(self.insts[i as usize].op, Op::Call(f, _) if f == dfn));
            if has_discard {
                for &s in successors(blk.term).iter() {
                    if !reaches[s] {
                        reaches[s] = true;
                        queue.push_back(s);
                    }
                }
            }
        }
        while let Some(b) = queue.pop_front() {
            for &s in successors(self.blocks[b].term).iter() {
                if !reaches[s] {
                    reaches[s] = true;
                    queue.push_back(s);
                }
            }
        }
        reaches
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, repl: &[Option<V>], v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, depth - 1);
                self.learn(repl, b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, depth - 1);
                self.learn(repl, b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                // If exactly one arm is a constant equal to `!holds`, the select
                // can evaluate to `holds` only by taking the other arm.
                let is_bool_k = |val: V, expected: bool| {
                    self.int_k(val) == Some((1, u64::from(expected)))
                };
                match (is_bool_k(t, !holds), is_bool_k(f, !holds)) {
                    (true, false) => {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, holds, facts, depth - 1);
                    }
                    (false, true) => {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, holds, facts, depth - 1);
                    }
                    (false, false) => {
                        if t == f {
                            self.learn(repl, t, holds, facts, depth - 1);
                        } else if !holds && t == c {
                            self.learn(repl, c, false, facts, depth - 1);
                            self.learn(repl, f, false, facts, depth - 1);
                        } else if holds && f == c {
                            self.learn(repl, c, true, facts, depth - 1);
                            self.learn(repl, t, true, facts, depth - 1);
                        } else {
                            // Common-conjunct (`holds == true`, `Bin::And`) or
                            // common-disjunct (`holds == false`, `Bin::Or`) learning:
                            // any value implied by BOTH arms must equal `holds`
                            // regardless of `c`.
                            let want_op = if holds { Bin::And } else { Bin::Or };
                            let implied = |v: V| -> [Option<V>; 3] {
                                if let V::Inst(j) = v
                                    && let Op::Bin(op, x, y) = self.insts[j as usize].op
                                    && op == want_op
                                {
                                    [Some(v), Some(resolve(repl, x)), Some(resolve(repl, y))]
                                } else {
                                    [Some(v), None, None]
                                }
                            };
                            let ts = implied(t);
                            let fs = implied(f);
                            for tv in ts.into_iter().flatten() {
                                if fs.contains(&Some(tv)) {
                                    self.learn(repl, tv, holds, facts, depth - 1);
                                }
                            }
                        }
                    }
                    (true, true) => {}
                }
            }
            // The comparison itself and its opposite, both canonicalised so
            // flipped operands (`b > a` vs `a < b`) hit the same entry.
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        facts.compares.entry(key)
                    {
                        e.insert(val);
                        facts.compares_undo.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    // Even identical SSA operands can choose opposite zero signs through
    // undef. Only follow producers whose results are stable across uses.
    fn is_legacy_square(&self, a: V, b: V) -> bool {
        a == b && self.stable_square_input(a, &mut ProofMemo::new())
    }

    fn stable_square_input(&self, v: V, memo: &mut ProofMemo<bool, 32>) -> bool {
        if let V::Const(c) = v {
            return match &self.consts[c as usize].1 {
                Const::Int(_) | Const::Float(_) => true,
                Const::Aggregate(fields) => {
                    fields.iter().all(|&x| self.int_k(V::Const(x)).is_some())
                }
                Const::Undef => false,
            };
        }
        let V::Inst(i) = v else { return false };
        memo.prove(i, |memo| self.stable_square_inst(i, memo))
    }

    fn stable_square_inst(&self, i: u32, memo: &mut ProofMemo<bool, 32>) -> bool {
        let mut stable = |x| self.stable_square_input(x, memo);
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Cast(Cast::Bitcast | Cast::UiToFp | Cast::SiToFp, x) => stable(*x),
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, x, y)
            | Op::Cmp(_, x, y) => stable(*x) && stable(*y),
            // Opcode 4 also names integer division, which can produce poison.
            Op::Bin(Bin::SDiv, x, y) if self.types[inst.ty.0 as usize] == TypeDef::Float => {
                self.float_k(*y).is_some_and(f32::is_normal) && stable(*x)
            }
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, x, y) => {
                matches!(self.int_k(*y), Some((32, 0..=31))) && stable(*x)
            }
            Op::Select(c, x, y) => stable(*c) && stable(*x) && stable(*y),
            Op::Phi(incoming) => {
                (1..=8).contains(&incoming.len()) && incoming.iter().all(|&(x, _)| stable(x))
            }
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                "dx.op.unary.f32" => {
                    matches!(args.as_slice(), [op, x]
                        if matches!(self.int_value(*op), Some(6 | 7 | 12 | 13 | 24)) && stable(*x))
                }
                "dx.op.binary.f32" => {
                    matches!(args.as_slice(), [op, x, y]
                        if matches!(self.int_value(*op), Some(35 | 36)) && stable(*x) && stable(*y))
                }
                "dx.op.tertiary.f32" => {
                    matches!(args.as_slice(), [op, x, y, z]
                        if self.int_value(*op) == Some(46) && stable(*x) && stable(*y) && stable(*z))
                }
                "dx.op.binary.i32" => {
                    self.umin_args(*f, args).is_some_and(|(x, y)| stable(x) && stable(y))
                }
                "dx.op.threadIdInGroup.i32"
                | "dx.op.createHandleFromBinding"
                | "dx.op.createHandleFromHeap"
                | "dx.op.annotateHandle" => args.iter().copied().all(stable),
                _ => false,
            },
            Op::Extract(V::Inst(j), lane) if *lane < 4 => {
                let Op::Call(f, args) = &self.insts[*j as usize].op else { return false };
                match self.funcs[*f as usize].name.as_str() {
                    "dx.op.cbufferLoadLegacy.i32" => args.iter().copied().all(stable),
                    // Raw buffers take an unused undef element offset. Only
                    // lanes requested by the mask have a defined result.
                    "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32" => {
                        self.raw_load_mask(args).is_some_and(|mask| mask & (1 << lane) != 0)
                            && (self.is_undef(args[3]) || stable(args[3]))
                            && stable(args[1])
                            && stable(args[2])
                            && stable(args[5])
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_pos_normal_f32_const(&self, v: V) -> bool {
        self.float_k(v).is_some_and(|k| k.is_normal() && k > 0.0)
    }

    /// For a finite magnitude just above a power of two, a rounded f32
    /// logarithm can miss the extra bit. Bound all subnormals by 2^-126.
    fn magnitude_ceiling(x: f32) -> f32 {
        let bits = x.abs().to_bits();
        let biased = bits >> 23;
        if biased == 0 {
            return -126.0;
        }
        (biased + u32::from(bits & 0x7f_ffff != 0)) as f32 - 127.0
    }

    /// Computes conservative, sound [`FloatNonNeg`] properties of an `f32` SSA
    /// value, valid under both FTZ=0 and FTZ=1.
    fn float_nonneg_info(&self, v: V) -> FloatNonNeg {
        const MAX_DEPTH: u32 = 8;
        self.float_nonneg_rec(v, MAX_DEPTH, &mut ProofMemo::new())
    }

    fn float_nonneg_rec(&self, v: V, depth: u32, memo: &mut ProofMemo<FloatNonNeg, 64>) -> FloatNonNeg {
        if let Some(f) = self.float_k(v) {
            return FloatNonNeg {
                bound: f.is_finite().then(|| Self::magnitude_ceiling(f)),
                nonneg_zero: !f.is_nan() && f.is_sign_positive(),
                unit_interval: (0.0..=1.0).contains(&f),
            };
        }
        let V::Inst(i) = v else {
            return FloatNonNeg::default();
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return FloatNonNeg::default();
        }
        let Some(depth) = depth.checked_sub(1) else {
            return FloatNonNeg::default();
        };
        memo.prove(i, |memo| self.float_nonneg_inst(i, depth, memo))
    }

    fn float_nonneg_inst(&self, i: u32, depth: u32, memo: &mut ProofMemo<FloatNonNeg, 64>) -> FloatNonNeg {
        let mut info = |x: V| self.float_nonneg_rec(x, depth, memo);
        // Derived arithmetic caps below 2^126 to rule out overflow into `±Inf`.
        let held = |e: f32| (e < 126.0).then_some(e);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return FloatNonNeg::default();
                };
                if bits <= 64 {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: true,
                        unit_interval: bits == 1,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::SiToFp, x) => {
                let Some(bits) = self.int_bits(self.type_of(*x)) else {
                    return FloatNonNeg::default();
                };
                if bits <= 64 {
                    FloatNonNeg {
                        bound: Some(bits as f32),
                        nonneg_zero: false,
                        unit_interval: false,
                    }
                } else {
                    FloatNonNeg::default()
                }
            }
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.insts[i as usize].ty
                {
                    return info(y);
                }
                FloatNonNeg::default()
            }
            Op::Bin(Bin::Add, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                if pb.unit_interval
                    && let Some(ka) = self.float_k(*a)
                    && ka.is_finite()
                    && ka >= 1.0
                {
                    return FloatNonNeg {
                        bound: pa.bound,
                        nonneg_zero: true,
                        unit_interval: ka == 1.0,
                    };
                }
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: false,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                let same = self.is_legacy_square(*a, *b);
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea + eb)),
                    nonneg_zero: same || (pa.nonneg_zero && pb.nonneg_zero),
                    unit_interval: (pa.unit_interval && pb.unit_interval)
                        || (same && pa.bound.is_some_and(|e| e <= 0.0)),
                }
            }
            // As in max_abs_f32, binary opcode 4 is FDiv for a float result.
            Op::Bin(Bin::SDiv, a, b) => {
                let Some(k) = self.float_k(*b).filter(|k| k.is_normal()) else {
                    return FloatNonNeg::default();
                };
                // The exponent field gives the lower power of two exactly,
                // even one ULP below the next power (e.g. 0x417f_ffff).
                let lower = (k.abs().to_bits() >> 23) as f32 - 127.0;
                let bound = info(*a).bound.and_then(|e| held(e - lower));
                // Only an unsigned conversion or a constant +0 or >= 1 has
                // this proof. A nonzero result must remain normal under FTZ.
                let whole = match *a {
                    V::Inst(i) => matches!(self.insts[i as usize].op, Op::Cast(Cast::UiToFp, _)),
                    _ => self.float_k(*a).is_some_and(|x| x.to_bits() == 0 || x >= 1.0),
                };
                FloatNonNeg {
                    bound,
                    nonneg_zero: bound.is_some() && whole && k > 0.0 && lower < 125.0,
                    unit_interval: false,
                }
            }
            Op::Select(_, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: pa.unit_interval && pb.unit_interval,
                }
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    return FloatNonNeg::default();
                }
                let mut acc = info(incoming[0].0);
                for &(val, _) in &incoming[1..] {
                    let p = info(val);
                    acc.bound = acc.bound.zip(p.bound).map(|(ea, eb)| ea.max(eb));
                    acc.nonneg_zero &= p.nonneg_zero;
                    acc.unit_interval &= p.unit_interval;
                    if acc.bound.is_none() && !acc.nonneg_zero {
                        return FloatNonNeg::default();
                    }
                }
                acc
            }
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return FloatNonNeg::default();
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    // Saturate clamps infinities and maps NaN to zero, but can
                    // preserve -0 on a tie. Only inherit a proven clear sign.
                    ("dx.op.unary.f32", 7, [x]) => FloatNonNeg {
                        bound: Some(0.0),
                        nonneg_zero: info(*x).nonneg_zero,
                        unit_interval: true,
                    },
                    // FAbs: clears bit 31 unconditionally.
                    ("dx.op.unary.f32", 6, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound,
                            nonneg_zero: true,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // Exp (2^x): sign bit is always 0 for non-NaN; |x| <= 2^e <= 64 -> 2^x <= 2^(2^e).
                    ("dx.op.unary.f32", 21, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.and_then(|e| (e <= 6.0).then(|| 2f32.powf(e).ceil())),
                            nonneg_zero: true,
                            unit_interval: false,
                        }
                    }
                    // Rsqrt: rsqrt(-0.0) == -Inf, so require x already nonneg_zero.
                    ("dx.op.unary.f32", 25, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: None,
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    // Sqrt: IEEE sqrt(-0.0) == -0.0, so require x already nonneg_zero.
                    ("dx.op.unary.f32", 24, [x]) => {
                        let px = info(*x);
                        if px.nonneg_zero {
                            FloatNonNeg {
                                bound: px.bound.map(|e| (e * 0.5).ceil()),
                                nonneg_zero: true,
                                unit_interval: px.unit_interval,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Frc: finite nonneg input -> [+0.0, 1.0); conservative on negative/-0.0.
                    ("dx.op.unary.f32", 22, [x]) => {
                        let px = info(*x);
                        if px.bound.is_some() {
                            FloatNonNeg {
                                bound: Some(0.0),
                                nonneg_zero: px.nonneg_zero,
                                unit_interval: px.nonneg_zero,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Cos / Sin of finite input -> [-1.0, 1.0].
                    ("dx.op.unary.f32", 12 | 13, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|_| 0.0),
                            nonneg_zero: false,
                            unit_interval: false,
                        }
                    }
                    // Round_ne / Round_ni / Round_pi / Round_z.
                    ("dx.op.unary.f32", 26..=29, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|e| e.ceil().max(0.0)),
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // FMax / FMin: strictly positive normal constant in FMax guarantees
                    // result >= k > 0.0 (even for -0.0, -Inf, or NaN); FMax(x, +0.0) is
                    // intentionally NOT treated as nonneg_zero (IEEE-754-2008 max(-0.0, +0.0)).
                    ("dx.op.binary.f32", 35 | 36, [a, b]) => {
                        let (pa, pb) = (info(*a), info(*b));
                        let mut bound = pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb));
                        let mut clamp_unit = false;
                        if bound.is_none() {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, outer_k) =
                                if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            if let Some(ko) = self.float_k(outer_k).filter(|k| k.is_finite())
                                && let V::Inst(j) = inner
                                && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                                && self.funcs[*ifn as usize].name == "dx.op.binary.f32"
                                && iargs.first().and_then(|&x| self.int_k(x)).map(|x| x.1)
                                    == Some(other)
                                && let Some(&inner_k) =
                                    iargs[1..].iter().find(|&&x| self.float_k(x).is_some())
                                && let Some(ki) = self.float_k(inner_k).filter(|k| k.is_finite())
                            {
                                let eo = Self::magnitude_ceiling(ko);
                                let ei = Self::magnitude_ceiling(ki);
                                bound = Some(eo.max(ei));
                                clamp_unit = self.is_pos_normal_f32_const(outer_k)
                                    && self.is_pos_normal_f32_const(inner_k)
                                    && ko <= 1.0
                                    && ki <= 1.0;
                            }
                        }
                        let nonneg_zero = if code == 35 {
                            (pa.nonneg_zero && pb.nonneg_zero)
                                || self.is_pos_normal_f32_const(*a)
                                || self.is_pos_normal_f32_const(*b)
                        } else {
                            pa.nonneg_zero && pb.nonneg_zero
                        };
                        let unit_interval = (pa.unit_interval && pb.unit_interval) || clamp_unit;
                        FloatNonNeg {
                            bound,
                            nonneg_zero,
                            unit_interval,
                        }
                    }
                    // FMad(a, b, c) = a * b + c.
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        let (pa, pb, pc) = (info(*a), info(*b), info(*c));
                        let ab_nonneg = self.is_legacy_square(*a, *b) || (pa.nonneg_zero && pb.nonneg_zero);
                        FloatNonNeg {
                            bound: pa
                                .bound
                                .zip(pb.bound)
                                .zip(pc.bound)
                                .and_then(|((ea, eb), ec)| held((ea + eb).max(ec) + 1.0)),
                            nonneg_zero: ab_nonneg && pc.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    _ => FloatNonNeg::default(),
                }
            }
            _ => FloatNonNeg::default(),
        }
    }

    /// The caller matched the zero comparisons against the multiply operands.
    /// With a single comparison only the *other* operand must be finite:
    /// infinity or NaN on the tested side keeps the original product.
    fn legacy_product_is_exact(&self, a: V, b: V, single_guard: Option<V>) -> bool {
        if self.is_legacy_square(a, b) {
            return true;
        }
        if self.is_provably_finite_f32(a, 6)
            && self.is_provably_finite_f32(b, 6)
            && self.is_provably_nonneg_f32(a, 6)
            && self.is_provably_nonneg_f32(b, 6)
        {
            return true;
        }
        let pa = self.float_nonneg_info(a);
        if !pa.nonneg_zero {
            return false;
        }
        let pb = self.float_nonneg_info(b);
        pb.nonneg_zero
            && (pa.bound.is_some() || single_guard == Some(a) || self.is_pos_normal_f32_const(b))
            && (pb.bound.is_some() || single_guard == Some(b) || self.is_pos_normal_f32_const(a))
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// Whether constant `v` (`from -> to`) can be bitcast without emitting an instruction.
    fn can_const_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let Some(to_ty) = self.types.get(to.0 as usize) else {
            return false;
        };
        let Some(from_ty) = self.types.get(from.0 as usize) else {
            return false;
        };
        let to_float = matches!(to_ty, TypeDef::Float);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Float(_))
                if (*from_ty == TypeDef::Float && self.int_bits(to) == Some(32))
                    || (*from_ty == TypeDef::Half && self.int_bits(to) == Some(16)) =>
            {
                true
            }
            Some(Const::Undef) => true,
            _ => false,
        }
    }

    /// Whether `v` (`from -> to`) can be reinterpreted without emitting a bitcast instruction.
    fn can_free_bitcast(&self, v: V, from: Ty, to: Ty) -> bool {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return true;
        }
        self.can_const_bitcast(v, from, to)
    }

    /// Constant bitcast `from -> to` without emitting an instruction,
    /// rejecting signaling-NaN integer bit patterns into `f32`.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        let V::Const(c) = v else { return None };
        let to_ty = self.types.get(to.0 as usize)?;
        let from_ty = self.types.get(from.0 as usize)?;
        let to_float = matches!(to_ty, TypeDef::Float);
        let to_half = matches!(to_ty, TypeDef::Half);
        match self.consts.get(c as usize)?.1 {
            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = bits as u32;
                if (b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0 {
                    return None;
                }
                Some(self.f32(b32))
            }
            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                let b16 = (bits as u32) as u16;
                if (b16 & 0x7e00) == 0x7c00 && (b16 & 0x01ff) != 0 {
                    return None;
                }
                Some(self.f16(b16))
            }
            Const::Float(bits) if *from_ty == TypeDef::Float && self.int_bits(to) == Some(32) => {
                Some(self.int_const(to, i64::from(bits as i32)))
            }
            Const::Float(bits) if *from_ty == TypeDef::Half && self.int_bits(to) == Some(16) => {
                Some(self.int_const(to, i64::from(bits as i16)))
            }
            Const::Undef => Some(self.undef(to)),
            _ => None,
        }
    }

    /// Reinterprets `v` (`from -> to`) for free when `v` is an inverse bitcast
    /// from `to` or a bitcastable constant.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if let V::Inst(j) = v
            && let Op::Cast(Cast::Bitcast, z) = self.insts[j as usize].op
            && self.type_of(z) == to
        {
            return Some(z);
        }
        self.const_bitcast(v, from, to)
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// Whether `f` with `args` is `dx.op.binary.i32` `UMin` (opcode 40),
    /// returning its two operands `(a, b)`.
    fn umin_args(&self, f: u32, args: &[V]) -> Option<(V, V)> {
        if args.len() == 3
            && self.int_k(args[0]) == Some((32, 40))
            && self.funcs[f as usize].name == "dx.op.binary.i32"
        {
            Some((args[1], args[2]))
        } else {
            None
        }
    }

    /// Whether `v` is a `Const::Undef`.
    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// If `v` is an `i1` boolean NOT (`xor x, true`), returns `Some(x)`.
    fn is_i1_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Float/half `double_fneg`: `fsub(-0.0, fsub(-0.0, x)) -> x` and
                // `fsub(-0.0, const_f) -> -const_f` (exact IEEE sign-bit flip).
                if op == Bin::Sub && self.types[ty.0 as usize] == TypeDef::Float {
                    if self.float_k(a).is_some_and(|k| k.to_bits() == 0x8000_0000) {
                        if let Some(kb) = self.float_k(b) {
                            let bits = kb.to_bits();
                            let is_snan = (bits & 0x7fc0_0000) == 0x7f80_0000
                                && (bits & 0x003f_ffff) != 0;
                            if !is_snan {
                                return Some(self.f32(bits ^ 0x8000_0000));
                            }
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Sub, a2, x) = self.insts[j as usize].op
                            && self.types[self.insts[j as usize].ty.0 as usize] == TypeDef::Float
                            && self.float_k(a2).is_some_and(|k| k.to_bits() == 0x8000_0000)
                        {
                            return Some(x);
                        }
                    }
                    return None;
                }
                if op == Bin::Sub && self.types[ty.0 as usize] == TypeDef::Half {
                    let half_bits = |v: V| -> Option<u16> {
                        let V::Const(ci) = v else { return None };
                        match self.consts.get(ci as usize)? {
                            (t, Const::Float(bits)) if self.types[t.0 as usize] == TypeDef::Half => {
                                Some(*bits as u16)
                            }
                            _ => None,
                        }
                    };
                    if half_bits(a) == Some(0x8000) {
                        if let Some(b16) = half_bits(b) {
                            let is_snan = (b16 & 0x7e00) == 0x7c00 && (b16 & 0x01ff) != 0;
                            if !is_snan {
                                return Some(self.f16(b16 ^ 0x8000));
                            }
                        }
                        if let V::Inst(j) = b
                            && let Op::Bin(Bin::Sub, a2, x) = self.insts[j as usize].op
                            && self.types[self.insts[j as usize].ty.0 as usize] == TypeDef::Half
                            && half_bits(a2) == Some(0x8000)
                        {
                            return Some(x);
                        }
                    }
                    return None;
                }
                // Other floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    _ => {}
                }
                match op {
                    Bin::UDiv => {
                        if let Some(k) = kb
                            && k > 1
                            && k.is_power_of_two()
                        {
                            let shift = u64::from(k.trailing_zeros());
                            let ks = self.k(ty, bits, shift);
                            self.insts[i as usize].op = Op::Bin(Bin::LShr, a, ks);
                            *changed = true;
                        }
                        None
                    }
                    Bin::URem => {
                        if let Some(k) = kb {
                            if k == 1 {
                                return Some(self.k(ty, bits, 0));
                            }
                            if k > 1 && k.is_power_of_two() {
                                let km = self.k(ty, bits, k - 1);
                                self.insts[i as usize].op = Op::Bin(Bin::And, a, km);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::Xor => {
                        if a == b && !self.is_undef(a) {
                            return Some(self.k(ty, bits, 0));
                        }
                        let (other, k_outer) = match (ka, kb) {
                            (None, Some(k)) => (a, k),
                            (Some(k), None) => (b, k),
                            _ => return None,
                        };
                        if let V::Inst(j) = other
                            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
                        {
                            let inner = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k_inner))) => Some((x, k_inner)),
                                (Some((_, k_inner)), None) => Some((y, k_inner)),
                                _ => None,
                            };
                            if let Some((base, k_inner)) = inner {
                                let combined = (k_outer ^ k_inner) & all;
                                if combined == 0 {
                                    return Some(base);
                                }
                                let kc = self.k(ty, bits, combined);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, base, kc);
                                *changed = true;
                            }
                        }
                        None
                    }
                    Bin::And => {
                        let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                            matches!(
                                inner,
                                V::Inst(j) if matches!(
                                    m.insts[j as usize].op,
                                    Op::Bin(Bin::And, x, y) if x == needle || y == needle
                                )
                            )
                        };
                        if is_and_with(self, b, a) {
                            return Some(b);
                        }
                        if is_and_with(self, a, b) {
                            return Some(a);
                        }
                        let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                            !m.is_undef(needle)
                                && matches!(
                                    inner,
                                    V::Inst(j) if matches!(
                                        m.insts[j as usize].op,
                                        Op::Bin(Bin::Or, x, y)
                                            if (x == needle && !m.is_undef(y))
                                                || (y == needle && !m.is_undef(x))
                                    )
                                )
                        };
                        if is_or_with(self, b, a) {
                            return Some(a);
                        }
                        if is_or_with(self, a, b) {
                            return Some(b);
                        }
                        let is_not_of = |m: &Self, v: V, target: V| -> bool {
                            if m.is_undef(target) {
                                return false;
                            }
                            let V::Inst(j) = v else { return false };
                            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                                return false;
                            };
                            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                        };
                        if is_not_of(self, b, a) || is_not_of(self, a, b) {
                            return Some(self.k(ty, bits, 0));
                        }
                        // `and(and(x, k1), k2) -> and(x, k1 & k2)` and redundant top-bit mask.
                        if let Some((other, k_outer)) = match (ka, kb) {
                            (None, Some(k)) => Some((a, k)),
                            (Some(k), None) => Some((b, k)),
                            _ => None,
                        } {
                            if bits == 32 {
                                let k32 = k_outer as u32;
                                let max_v = self.known_u32_max(other, 12);
                                let top_mask = if max_v == 0 {
                                    0u32
                                } else {
                                    u32::MAX >> max_v.leading_zeros()
                                };
                                if (k32 & top_mask) == top_mask {
                                    return Some(other);
                                }
                                let low_zeros = self.known_align(other, 12) - 1;
                                if low_zeros != 0 {
                                    // Mask tests only provably-zero low bits (e.g. `aligned4 & 3 == 0`).
                                    if (k32 & !low_zeros) == 0 {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    // Mask clears only provably-zero low bits (e.g. `aligned4 & !3 == aligned4`).
                                    if (k32 | low_zeros) == u32::MAX {
                                        return Some(other);
                                    }
                                }
                            }
                            if let V::Inst(j) = other {
                                match self.insts[j as usize].op {
                                    Op::Bin(Bin::And, x, y) => {
                                        let inner = match (self.int_k(x), self.int_k(y)) {
                                            (None, Some((_, k_inner))) => Some((x, k_inner)),
                                            (Some((_, k_inner)), None) => Some((y, k_inner)),
                                            _ => None,
                                        };
                                        if let Some((base, k_inner)) = inner {
                                            let combined = (k_outer & k_inner) & all;
                                            if combined == 0 {
                                                return Some(self.k(ty, bits, 0));
                                            }
                                            if combined == k_inner {
                                                return Some(other);
                                            }
                                            let kc = self.k(ty, bits, combined);
                                            self.insts[i as usize].op = Op::Bin(Bin::And, base, kc);
                                            *changed = true;
                                        }
                                    }
                                    // `and(or(shl(hi, s), lo), mask) -> and(lo, mask)` when `shl(_, s)`
                                    // has zero bits in `mask` (e.g. `s >= 16` and `mask == 0xffff`).
                                    Op::Bin(Bin::Or, x, y) if bits == 32 => {
                                        let km = k_outer as u32;
                                        let shl_disjoint = |v: V| -> bool {
                                            let V::Inst(si) = v else { return false };
                                            matches!(
                                                self.insts[si as usize].op,
                                                Op::Bin(Bin::Shl, _, s)
                                                    if self.int_k(s).is_some_and(|(_, sh)| {
                                                        sh < 32 && (km & (!0u32 << (sh as u32))) == 0
                                                    })
                                            )
                                        };
                                        let keep = if shl_disjoint(x) {
                                            Some(y)
                                        } else if shl_disjoint(y) {
                                            Some(x)
                                        } else {
                                            None
                                        };
                                        if let Some(lo) = keep {
                                            let kc = self.k(ty, bits, k_outer);
                                            self.insts[i as usize].op = Op::Bin(Bin::And, lo, kc);
                                            *changed = true;
                                            return self.simplify(i, changed);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        None
                    }
                    Bin::Or => {
                        let is_or_with = |m: &Self, inner: V, needle: V| -> bool {
                            matches!(
                                inner,
                                V::Inst(j) if matches!(
                                    m.insts[j as usize].op,
                                    Op::Bin(Bin::Or, x, y) if x == needle || y == needle
                                )
                            )
                        };
                        if is_or_with(self, b, a) {
                            return Some(b);
                        }
                        if is_or_with(self, a, b) {
                            return Some(a);
                        }
                        let is_and_with = |m: &Self, inner: V, needle: V| -> bool {
                            !m.is_undef(needle)
                                && matches!(
                                    inner,
                                    V::Inst(j) if matches!(
                                        m.insts[j as usize].op,
                                        Op::Bin(Bin::And, x, y)
                                            if (x == needle && !m.is_undef(y))
                                                || (y == needle && !m.is_undef(x))
                                    )
                                )
                        };
                        if is_and_with(self, b, a) {
                            return Some(a);
                        }
                        if is_and_with(self, a, b) {
                            return Some(b);
                        }
                        let is_not_of = |m: &Self, v: V, target: V| -> bool {
                            if m.is_undef(target) {
                                return false;
                            }
                            let V::Inst(j) = v else { return false };
                            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                                return false;
                            };
                            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
                        };
                        if is_not_of(self, b, a) || is_not_of(self, a, b) {
                            return Some(self.k(ty, bits, all));
                        }
                        // `or(or(x, k1), k2) -> or(x, k1 | k2)`
                        if let Some((other, k_outer)) = match (ka, kb) {
                            (None, Some(k)) => Some((a, k)),
                            (Some(k), None) => Some((b, k)),
                            _ => None,
                        } && let V::Inst(j) = other
                            && let Op::Bin(Bin::Or, x, y) = self.insts[j as usize].op
                        {
                            let inner = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k_inner))) => Some((x, k_inner)),
                                (Some((_, k_inner)), None) => Some((y, k_inner)),
                                _ => None,
                            };
                            if let Some((base, k_inner)) = inner {
                                let combined = (k_outer | k_inner) & all;
                                if combined == all {
                                    return Some(self.k(ty, bits, all));
                                }
                                if combined == k_inner {
                                    return Some(other);
                                }
                                let kc = self.k(ty, bits, combined);
                                self.insts[i as usize].op = Op::Bin(Bin::Or, base, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        // `or(and(x, m1), and(x, m2)) -> and(x, m1 | m2)` (or `x` when `m1 | m2 == all`).
                        let split_and_const = |m: &Self, v: V| -> Option<(V, u64)> {
                            let V::Inst(j) = v else { return None };
                            let Op::Bin(Bin::And, x, y) = m.insts[j as usize].op else {
                                return None;
                            };
                            match (m.int_k(x), m.int_k(y)) {
                                (None, Some((_, k))) => Some((x, k)),
                                (Some((_, k)), None) => Some((y, k)),
                                _ => None,
                            }
                        };
                        if let (Some((x1, m1)), Some((x2, m2))) =
                            (split_and_const(self, a), split_and_const(self, b))
                            && x1 == x2
                        {
                            let combined = (m1 | m2) & all;
                            if combined == all {
                                return Some(x1);
                            }
                            let km = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x1, km);
                            *changed = true;
                        }
                        None
                    }
                    Bin::Add => {
                        // `add(add(x, k1), k2) -> add(x, (k1 + k2) & all)`
                        if let Some((other, k_outer)) = match (ka, kb) {
                            (None, Some(k)) => Some((a, k)),
                            (Some(k), None) => Some((b, k)),
                            _ => None,
                        } && let V::Inst(j) = other
                            && let Op::Bin(Bin::Add, x, y) = self.insts[j as usize].op
                        {
                            let inner = match (self.int_k(x), self.int_k(y)) {
                                (None, Some((_, k_inner))) => Some((x, k_inner)),
                                (Some((_, k_inner)), None) => Some((y, k_inner)),
                                _ => None,
                            };
                            if let Some((base, k_inner)) = inner {
                                let combined = k_outer.wrapping_add(k_inner) & all;
                                if combined == 0 {
                                    return Some(base);
                                }
                                let kc = self.k(ty, bits, combined);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, base, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        // Disjoint bitmask sum: `add(and(x, m1), and(x, m2)) -> and(x, m1 | m2)`
                        // (folds `((flat >> 6) << 6) + (flat & 63) -> flat`!).
                        let split_and_const = |m: &Self, v: V| -> Option<(V, u64)> {
                            let V::Inst(j) = v else { return None };
                            let Op::Bin(Bin::And, x, y) = m.insts[j as usize].op else {
                                return None;
                            };
                            match (m.int_k(x), m.int_k(y)) {
                                (None, Some((_, k))) => Some((x, k)),
                                (Some((_, k)), None) => Some((y, k)),
                                _ => None,
                            }
                        };
                        if let (Some((x1, m1)), Some((x2, m2))) =
                            (split_and_const(self, a), split_and_const(self, b))
                            && x1 == x2
                            && (m1 & m2) == 0
                        {
                            let combined = (m1 | m2) & all;
                            if combined == all {
                                return Some(x1);
                            }
                            let km = self.k(ty, bits, combined);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x1, km);
                            *changed = true;
                        }
                        None
                    }
                    Bin::LShr => {
                        // `lshr(lshr(x, s1), s2) -> lshr(x, s1 + s2)` (or `0` if `s1 + s2 >= bits`),
                        // `lshr(shl(y, s), s) -> y` (if top `s` bits are 0) else `and(y, (1<<(bits-s))-1)`.
                        // `lshr(or(shl(hi, s), lo), s) -> hi` (when `lo < (1<<s)` and `hi <= keep_mask`)
                        // else `and(hi, keep_mask)` (e.g. unpacking high f16 half at `s == 16`).
                        if let Some(s) = kb
                            && s > 0
                            && s < u64::from(bits)
                            && let V::Inst(j) = a
                        {
                            let keep_mask = (1u64 << (u64::from(bits) - s)) - 1;
                            match self.insts[j as usize].op {
                                Op::Bin(Bin::LShr, x, ks1)
                                    if let Some((_, s1)) = self.int_k(ks1)
                                        && s1 < u64::from(bits) =>
                                {
                                    let total = s + s1;
                                    if total >= u64::from(bits) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    let kt = self.k(ty, bits, total);
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, kt);
                                    *changed = true;
                                }
                                Op::Bin(Bin::Shl, y, ks2)
                                    if self.int_k(ks2).is_some_and(|(_, s2)| s2 == s) =>
                                {
                                    if bits == 32 && u64::from(self.known_u32_max(y, 12)) <= keep_mask {
                                        return Some(y);
                                    }
                                    let km = self.k(ty, bits, keep_mask);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, y, km);
                                    *changed = true;
                                }
                                Op::Bin(Bin::Or, x, y) if bits == 32 => {
                                    let lo_limit = (1u32 << (s as u32)) - 1;
                                    let shl_s = |v: V| -> Option<V> {
                                        let V::Inst(si) = v else { return None };
                                        match self.insts[si as usize].op {
                                            Op::Bin(Bin::Shl, hi, ks2)
                                                if self.int_k(ks2).is_some_and(|(_, s2)| s2 == s) =>
                                            {
                                                Some(hi)
                                            }
                                            _ => None,
                                        }
                                    };
                                    let unpacked = if let Some(hi) = shl_s(x)
                                        && self.known_u32_max(y, 12) <= lo_limit
                                    {
                                        Some(hi)
                                    } else if let Some(hi) = shl_s(y)
                                        && self.known_u32_max(x, 12) <= lo_limit
                                    {
                                        Some(hi)
                                    } else {
                                        None
                                    };
                                    if let Some(hi) = unpacked {
                                        if u64::from(self.known_u32_max(hi, 12)) <= keep_mask {
                                            return Some(hi);
                                        }
                                        let km = self.k(ty, bits, keep_mask);
                                        self.insts[i as usize].op = Op::Bin(Bin::And, hi, km);
                                        *changed = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    Bin::AShr => {
                        // `ashr(ashr(x, s1), s2) -> ashr(x, min(s1 + s2, bits - 1))` and
                        // `ashr(shl(y, s), s) -> y` when sign bit and above of `y` are provably 0.
                        if let Some(s) = kb
                            && s > 0
                            && s < u64::from(bits)
                            && let V::Inst(j) = a
                        {
                            match self.insts[j as usize].op {
                                Op::Bin(Bin::AShr, x, ks1)
                                    if let Some((_, s1)) = self.int_k(ks1)
                                        && s1 < u64::from(bits) =>
                                {
                                    let total = (s + s1).min(u64::from(bits - 1));
                                    let kt = self.k(ty, bits, total);
                                    self.insts[i as usize].op = Op::Bin(Bin::AShr, x, kt);
                                    *changed = true;
                                }
                                Op::Bin(Bin::Shl, y, ks2)
                                    if bits == 32
                                        && self.int_k(ks2).is_some_and(|(_, s2)| s2 == s)
                                        && self.known_u32_max(y, 12) < (1u32 << (31 - s as u32)) =>
                                {
                                    return Some(y);
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    Bin::Shl => {
                        // `shl(shl(x, s1), s2) -> shl(x, s1 + s2)` (or `0` if `s1 + s2 >= bits`),
                        // `shl(lshr(x, s), s) -> and(x, !((1<<s)-1))` and
                        // `shl(and(lshr(x, s), m), s) -> and(x, (m << s) & all)`.
                        if let Some(s) = kb
                            && s > 0
                            && s < u64::from(bits)
                            && let V::Inst(j) = a
                        {
                            match self.insts[j as usize].op {
                                Op::Bin(Bin::Shl, x, ks1)
                                    if let Some((_, s1)) = self.int_k(ks1)
                                        && s1 < u64::from(bits) =>
                                {
                                    let total = s + s1;
                                    if total >= u64::from(bits) {
                                        return Some(self.k(ty, bits, 0));
                                    }
                                    let kt = self.k(ty, bits, total);
                                    self.insts[i as usize].op = Op::Bin(Bin::Shl, x, kt);
                                    *changed = true;
                                }
                                Op::Bin(Bin::LShr, x, ks2)
                                    if self.int_k(ks2).is_some_and(|(_, s2)| s2 == s) =>
                                {
                                    let low_cleared = (!((1u64 << s) - 1)) & all;
                                    let km = self.k(ty, bits, low_cleared);
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, km);
                                    *changed = true;
                                }
                                Op::Bin(Bin::And, p, q) => {
                                    let (lshr_v, m_val) = match (self.int_k(p), self.int_k(q)) {
                                        (None, Some((_, m))) => (Some(p), m),
                                        (Some((_, m)), None) => (Some(q), m),
                                        _ => (None, 0),
                                    };
                                    if let Some(V::Inst(lj)) = lshr_v
                                        && let Op::Bin(Bin::LShr, x, ks2) =
                                            self.insts[lj as usize].op
                                        && self.int_k(ks2).is_some_and(|(_, s2)| s2 == s)
                                    {
                                        let shifted_m = (m_val << s) & all;
                                        let km = self.k(ty, bits, shifted_m);
                                        self.insts[i as usize].op = Op::Bin(Bin::And, x, km);
                                        *changed = true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                if let (V::Const(x), V::Const(y)) = (a, b)
                    && let ((tx, Const::Float(x)), (ty, Const::Float(y))) =
                        (&self.consts[x as usize], &self.consts[y as usize])
                    && self.types[tx.0 as usize] == TypeDef::Float
                    && self.types[ty.0 as usize] == TypeDef::Float
                {
                    let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                    let unordered = x.is_nan() || y.is_nan();
                    // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                    // or unordered.
                    let holds = if unordered {
                        p & 8 != 0
                    } else {
                        (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                    };
                    return Some(self.bool(holds));
                }
                // `fcmp oeq x, 0.0` is unconditionally false when `x` is provably
                // normal, non-zero, and finite (e.g. `clamp(v, 1e-6, 1.0)`).
                if p == pred::OEQ {
                    let other = if self.float_k(b).is_some_and(|k| k == 0.0) {
                        Some(a)
                    } else if self.float_k(a).is_some_and(|k| k == 0.0) {
                        Some(b)
                    } else {
                        None
                    };
                    if other.is_some_and(|v| self.is_provably_nonzero_finite_f32(v)) {
                        return Some(self.bool(false));
                    }
                }
                None
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // `icmp ult (x + s), s` (from `shifted()` wrap check) is always
                // false when `x + s` cannot overflow `u32`.
                if p == pred::IULT
                    && let V::Inst(ai) = a
                    && let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op
                    && self.int_bits(self.insts[ai as usize].ty) == Some(32)
                {
                    let other = if y == b {
                        Some(x)
                    } else if x == b {
                        Some(y)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && u64::from(self.known_u32_max(other, 12))
                            + u64::from(self.known_u32_max(b, 12))
                            <= u64::from(u32::MAX)
                    {
                        return Some(self.bool(false));
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // Unsigned 32-bit range-bound folding via `known_u32_max`:
                // e.g. `128 < ((x & 127) + 1)` -> `false`, `((x & 127) + 1) == 0` -> `false`.
                if self.int_bits(self.type_of(a)) == Some(32) {
                    let is_nonwrap_pos_add = |m: &Self, v: V| -> bool {
                        let V::Inst(ai) = v else { return false };
                        let Op::Bin(Bin::Add, x, y) = m.insts[ai as usize].op else {
                            return false;
                        };
                        if let Some((32, k)) = m.int_k(y) {
                            let k = k as u32;
                            k > 0 && m.known_u32_max(x, 12) <= u32::MAX - k
                        } else if let Some((32, k)) = m.int_k(x) {
                            let k = k as u32;
                            k > 0 && m.known_u32_max(y, 12) <= u32::MAX - k
                        } else {
                            false
                        }
                    };
                    match (p, self.int_k(a), self.int_k(b)) {
                        (pred::IULT, Some((32, k)), None)
                            if self.known_u32_max(b, 12) <= k as u32 =>
                        {
                            return Some(self.bool(false));
                        }
                        (pred::IUGT, None, Some((32, k)))
                            if self.known_u32_max(a, 12) <= k as u32 =>
                        {
                            return Some(self.bool(false));
                        }
                        (pred::IULE, None, Some((32, k)))
                            if self.known_u32_max(a, 12) <= k as u32 =>
                        {
                            return Some(self.bool(true));
                        }
                        (pred::IUGE, Some((32, k)), None)
                            if self.known_u32_max(b, 12) <= k as u32 =>
                        {
                            return Some(self.bool(true));
                        }
                        (pred::EQ, None, Some((32, 0))) if is_nonwrap_pos_add(self, a) => {
                            return Some(self.bool(false));
                        }
                        (pred::EQ, Some((32, 0)), None) if is_nonwrap_pos_add(self, b) => {
                            return Some(self.bool(false));
                        }
                        (pred::NE, None, Some((32, 0))) if is_nonwrap_pos_add(self, a) => {
                            return Some(self.bool(true));
                        }
                        (pred::NE, Some((32, 0)), None) if is_nonwrap_pos_add(self, b) => {
                            return Some(self.bool(true));
                        }
                        // Alignment-impossible equality: if `other` has low `align-1` bits
                        // provably 0 and `k` has any of those bits set, `other == k` is false.
                        (pred::EQ | pred::NE, None, Some((32, k)))
                            if ((k as u32) & (self.known_align(a, 12) - 1)) != 0 =>
                        {
                            return Some(self.bool(p == pred::NE));
                        }
                        (pred::EQ | pred::NE, Some((32, k)), None)
                            if ((k as u32) & (self.known_align(b, 12) - 1)) != 0 =>
                        {
                            return Some(self.bool(p == pred::NE));
                        }
                        _ => {}
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t) == Some((1, 1))
                    && self.int_k(f) == Some((1, 0))
                {
                    return Some(c);
                }
                let mut inner = false;
                // Invert `select(xor(c, true), t, f)` -> `select(c, f, t)` for any type.
                while let Some(inner_c) = self.is_i1_not(c) {
                    if inner_c == c {
                        break;
                    }
                    c = inner_c;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !self.is_undef(c) {
                        // Under `c == true`: `and(c, x) == x` and `or(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = t else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, t2, _) if c2 == c => Some(t2),
                                Op::Bin(Bin::And, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::And, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != t => {
                                    t = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == false`: `or(c, x) == x` and `and(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = f else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, _, f2) if c2 == c => Some(f2),
                                Op::Bin(Bin::Or, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::Or, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != f => {
                                    f = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == true`: `c` and `or(c, x)` evaluate to `true`.
                        let t_implied_true = t == c
                            || matches!(
                                t,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::Or, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if t_implied_true {
                            t = self.bool(true);
                            inner = true;
                        }
                        // Under `c == false`: `c` and `and(c, x)` evaluate to `false`.
                        let f_implied_false = f == c
                            || matches!(
                                f,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::And, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if f_implied_false {
                            f = self.bool(false);
                            inner = true;
                        }
                        if t == f {
                            return Some(t);
                        }
                    }
                    let t_true = self.int_k(t) == Some((1, 1));
                    let t_false = self.int_k(t) == Some((1, 0));
                    let f_true = self.int_k(f) == Some((1, 1));
                    let f_false = self.int_k(f) == Some((1, 0));
                    if t_true && f_false {
                        return Some(c);
                    }
                    if t_false && f_true {
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if !self.is_undef(c) {
                        // `select(c, !c, f)` / `select(c, and(!c, x), f)` -> `and(!c, f)`
                        // (zero-alloc: `!c` already exists).
                        let t_not_c = if self.is_i1_not(t) == Some(c) {
                            Some(t)
                        } else if let V::Inst(x) = t
                            && let Op::Bin(Bin::And, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = t_not_c
                            && !self.is_undef(f)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, not_c, f);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                        // `select(c, t, !c)` / `select(c, t, or(!c, x))` -> `or(t, !c)`
                        // (zero-alloc: `!c` already exists).
                        let f_not_c = if self.is_i1_not(f) == Some(c) {
                            Some(f)
                        } else if let V::Inst(x) = f
                            && let Op::Bin(Bin::Or, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = f_not_c
                            && !self.is_undef(t)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, t, not_c);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                    }
                    if f_false && !self.is_undef(t) {
                        if t == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if t_true && !self.is_undef(f) {
                        if f == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                }
                if self.types[ty.0 as usize] == TypeDef::Float
                    && self.float_k(t).is_some_and(|k| k.to_bits() == 0)
                    && let V::Inst(m_id) = f
                    && self.insts[m_id as usize].ty == ty
                    && let Op::Bin(Bin::Mul, ma, mb) = self.insts[m_id as usize].op
                {
                    let eq_zero_operand = |m: &Self, v: V| -> Option<V> {
                        let V::Inst(ci) = v else { return None };
                        let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else {
                            return None;
                        };
                        if m.float_k(y).is_some_and(|k| k == 0.0) {
                            Some(x)
                        } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                            Some(y)
                        } else {
                            None
                        }
                    };
                    // Each rule below gives the select's own value, the sign of a zero
                    // product included: a finite or nonzero factor alone does not, as
                    // `-3 * 0` is -0 where the select gives +0.
                    if let Some(z_arg) = eq_zero_operand(self, c)
                        && (z_arg == ma || z_arg == mb)
                    {
                        // Half-finite legacy_mul: `select(fcmp oeq z_arg, 0.0, 0.0, fmul(ma, mb))`.
                        if self.is_provably_nonzero_finite_f32(z_arg) {
                            return Some(f);
                        }
                        if self.legacy_product_is_exact(ma, mb, Some(z_arg)) {
                            return Some(f);
                        }
                    } else if let V::Inst(oi) = c
                        && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                        && let (Some(z1), Some(z2)) =
                            (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                        && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                    {
                        // Full legacy_mul: `select(or(fcmp oeq a, 0.0, fcmp oeq b, 0.0), 0.0, fmul(a, b))`.
                        let nz_a = self.is_provably_nonzero_finite_f32(ma);
                        let nz_b = self.is_provably_nonzero_finite_f32(mb);
                        if nz_a && nz_b {
                            return Some(f);
                        }
                        // A proven nonzero factor already removes its comparison.
                        let single = if nz_a { Some(mb) } else if nz_b { Some(ma) } else { None };
                        if self.legacy_product_is_exact(ma, mb, single) {
                            return Some(f);
                        }
                        let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                        if nz_a {
                            c = c_mb;
                            inner = true;
                        } else if nz_b {
                            c = c_ma;
                            inner = true;
                        }
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // `bitcast(trunc(zext(bitcast(h)))) -> h` in one step.
                        if let Some((Cast::Trunc, t_in)) = through
                            && let V::Inst(zi) = t_in
                            && let Op::Cast(Cast::ZExt | Cast::SExt, z_in) = self.insts[zi as usize].op
                            && self.type_of(z_in) == from
                            && let V::Inst(bi) = z_in
                            && let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                            && self.type_of(h) == ty
                        {
                            return Some(h);
                        }
                        let is_i32_f32_pair = (self.int_bits(from) == Some(32)
                            && self.types[ty.0 as usize] == TypeDef::Float)
                            || (self.types[from.0 as usize] == TypeDef::Float
                                && self.int_bits(ty) == Some(32));
                        if is_i32_f32_pair
                            && let V::Inst(s) = x
                            && let Op::Select(c, a, b) = self.insts[s as usize].op
                            && self.can_free_bitcast(a, from, ty)
                            && self.can_free_bitcast(b, from, ty)
                        {
                            let a2 = self.free_bitcast(a, from, ty).expect("pre-checked a");
                            let b2 = self.free_bitcast(b, from, ty).expect("pre-checked b");
                            self.insts[i as usize].op = Op::Select(c, a2, b2);
                            *changed = true;
                            return None;
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Truncate to i16 peels off masked/packed high-half bits:
                        // - `trunc(and(y, 0xffff)) -> trunc(y)`
                        // - `trunc(or(shl(hi, 16), lo)) -> trunc(lo)`
                        // - `trunc(lshr(or(shl(hi, 16), lo), 16)) -> trunc(hi)` when `lo <= 0xffff`
                        if op == Cast::Trunc && to == 16 && self.int_bits(from) == Some(32) {
                            let peel = match x {
                                V::Inst(xi) => match self.insts[xi as usize].op {
                                    Op::Bin(Bin::And, a, b) => {
                                        if self.int_k(b).is_some_and(|(_, k)| (k as u32) & 0xFFFF == 0xFFFF) {
                                            Some(a)
                                        } else if self.int_k(a).is_some_and(|(_, k)| (k as u32) & 0xFFFF == 0xFFFF) {
                                            Some(b)
                                        } else {
                                            None
                                        }
                                    }
                                    Op::Bin(Bin::Or, a, b) => {
                                        let is_shl16_or_more = |v: V| -> bool {
                                            let V::Inst(si) = v else { return false };
                                            matches!(
                                                self.insts[si as usize].op,
                                                Op::Bin(Bin::Shl, _, s)
                                                    if self.int_k(s).is_some_and(|(_, k)| k >= 16 && k < 32)
                                            )
                                        };
                                        if is_shl16_or_more(a) {
                                            Some(b)
                                        } else if is_shl16_or_more(b) {
                                            Some(a)
                                        } else {
                                            None
                                        }
                                    }
                                    Op::Bin(Bin::LShr, y, s)
                                        if self.int_k(s) == Some((32, 16)) =>
                                    {
                                        if let V::Inst(yi) = y
                                            && let Op::Bin(Bin::Or, a, b) = self.insts[yi as usize].op
                                        {
                                            let shl16 = |v: V| -> Option<V> {
                                                let V::Inst(si) = v else { return None };
                                                match self.insts[si as usize].op {
                                                    Op::Bin(Bin::Shl, src, sh)
                                                        if self.int_k(sh) == Some((32, 16)) =>
                                                    {
                                                        Some(src)
                                                    }
                                                    _ => None,
                                                }
                                            };
                                            if let Some(hi) = shl16(a) && self.known_u32_max(b, 6) <= 0xFFFF {
                                                Some(hi)
                                            } else if let Some(hi) = shl16(b) && self.known_u32_max(a, 6) <= 0xFFFF {
                                                Some(hi)
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                },
                                _ => None,
                            };
                            if let Some(src) = peel {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, src);
                                *changed = true;
                                return self.simplify(i, changed);
                            }
                        }
                        None
                    }
                    Cast::FpTrunc => {
                        // `fptrunc(fpext(h: half) to f32) to half -> h` (fpext half->f32 is exact).
                        if let Some((Cast::FpExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    Cast::SiToFp => {
                        if self.types[ty.0 as usize] == TypeDef::Float
                            && let Some((32, k)) = self.int_k(x)
                        {
                            return Some(self.f32(((k as u32 as i32) as f32).to_bits()));
                        }
                        None
                    }
                    Cast::UiToFp => {
                        if self.types[ty.0 as usize] == TypeDef::Float
                            && let Some((32, k)) = self.int_k(x)
                        {
                            return Some(self.f32(((k as u32) as f32).to_bits()));
                        }
                        None
                    }
                    Cast::FpToSi => {
                        if self.int_bits(ty) == Some(32)
                            && let Some(kf) = self.float_k(x)
                            && kf.is_finite()
                            && (-2_147_483_648.0f32..2_147_483_648.0f32).contains(&kf)
                        {
                            return Some(self.k(ty, 32, u64::from((kf as i32) as u32)));
                        }
                        None
                    }
                    Cast::FpToUi => {
                        if self.int_bits(ty) == Some(32)
                            && let Some(kf) = self.float_k(x)
                            && kf.is_finite()
                            && (0.0f32..4_294_967_296.0f32).contains(&kf)
                        {
                            return Some(self.k(ty, 32, u64::from(kf as u32)));
                        }
                        None
                    }
                    Cast::FpExt => {
                        if self.types[ty.0 as usize] == TypeDef::Float
                            && let V::Const(ci) = x
                            && let (ht, Const::Float(bits)) = self.consts[ci as usize]
                            && self.types[ht.0 as usize] == TypeDef::Half
                        {
                            let h = bits as u16;
                            let is_snan = (h & 0x7e00) == 0x7c00 && (h & 0x01ff) != 0;
                            if !is_snan {
                                let sign = u32::from(h & 0x8000) << 16;
                                let exp = u32::from((h >> 10) & 0x1F);
                                let frac = u32::from(h & 0x03FF);
                                let fbits = if exp == 0 {
                                    if frac == 0 {
                                        sign
                                    } else {
                                        let lz = frac.leading_zeros() - 22;
                                        let f = (frac << (lz + 1)) & 0x03FF;
                                        sign | ((127 - 15 - lz) << 23) | (f << 13)
                                    }
                                } else if exp == 31 {
                                    sign | 0x7F80_0000 | (frac << 13)
                                } else {
                                    sign | ((exp + 112) << 23) | (frac << 13)
                                };
                                return Some(self.f32(fbits));
                            }
                        }
                        None
                    }
                }
            }
            Op::Call(f, ref args) => {
                // Constant-fold `unary.i32(Bfrev=30, k)`, `unaryBits.i32(Countbits=31/FirstbitLo=32, k)`,
                // and constant lane/quad broadcasts (`quadOp`, `quadReadLaneAt`, `waveReadLaneFirst`,
                // `waveReadLaneAt`).
                let fname = self.funcs[f as usize].name.as_str();
                // `dx.op.legacyF16ToF32(zext(bitcast(h: half))) -> fpext half h to float`.
                if fname == "dx.op.legacyF16ToF32"
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 131))
                    && self.types[ty.0 as usize] == TypeDef::Float
                    && let V::Inst(zi) = args[1]
                    && let Op::Cast(Cast::ZExt, b16) = self.insts[zi as usize].op
                    && let V::Inst(bi) = b16
                    && let Op::Cast(Cast::Bitcast, h) = self.insts[bi as usize].op
                    && self.types[self.type_of(h).0 as usize] == TypeDef::Half
                {
                    self.insts[i as usize].op = Op::Cast(Cast::FpExt, h);
                    *changed = true;
                    return None;
                }
                // `FAbs` (6) / `Saturate` (7) idempotence & constant folding on `f32`/`f16`.
                if (fname == "dx.op.unary.f32" || fname == "dx.op.unary.f16")
                    && args.len() == 2
                    && let Some((32, op_code @ (6 | 7))) = self.int_k(args[0])
                {
                    let arg = args[1];
                    if let V::Inst(ai) = arg
                        && let Op::Call(af, aargs) = &self.insts[ai as usize].op
                        && *af == f
                        && aargs.len() == 2
                        && self.int_k(aargs[0]) == Some((32, op_code))
                    {
                        return Some(arg);
                    }
                    if op_code == 6 {
                        if let V::Inst(ai) = arg
                            && let Op::Bin(Bin::Sub, z, inner) = self.insts[ai as usize].op
                            && ((fname == "dx.op.unary.f32"
                                && self.float_k(z).is_some_and(|k| k.to_bits() == 0x8000_0000))
                                || (fname == "dx.op.unary.f16"
                                    && matches!(z, V::Const(ci) if matches!(
                                        self.consts.get(ci as usize),
                                        Some((t, Const::Float(0x8000))) if self.types[t.0 as usize] == TypeDef::Half
                                    ))))
                        {
                            if let Op::Call(_, call_args) = &mut self.insts[i as usize].op {
                                call_args[1] = inner;
                            }
                            *changed = true;
                            return None;
                        }
                        if fname == "dx.op.unary.f32"
                            && let Some(kf) = self.float_k(arg)
                        {
                            let b = kf.to_bits();
                            let is_snan = (b & 0x7fc0_0000) == 0x7f80_0000 && (b & 0x003f_ffff) != 0;
                            if !is_snan {
                                return Some(self.f32(b & 0x7fff_ffff));
                            }
                        } else if fname == "dx.op.unary.f16"
                            && let V::Const(ci) = arg
                            && let (t, Const::Float(bits)) = self.consts[ci as usize]
                            && self.types[t.0 as usize] == TypeDef::Half
                        {
                            let h = bits as u16;
                            let is_snan = (h & 0x7e00) == 0x7c00 && (h & 0x01ff) != 0;
                            if !is_snan {
                                return Some(self.f16(h & 0x7fff));
                            }
                        }
                    } else if fname == "dx.op.unary.f32"
                        && let Some(kf) = self.float_k(arg)
                        && !kf.is_nan()
                    {
                        let r = if kf <= 0.0 {
                            0.0f32
                        } else if kf >= 1.0 {
                            1.0f32
                        } else {
                            kf
                        };
                        return Some(self.f32(r.to_bits()));
                    }
                }
                // Constant / identity folding for `dx.op.binary.i32` `IMax(37)`, `IMin(38)`, `UMax(39)`.
                if fname == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_bits(ty) == Some(32)
                    && let Some((32, op_code @ (37 | 38 | 39))) = self.int_k(args[0])
                {
                    let (a, b) = (args[1], args[2]);
                    if a == b {
                        return Some(a);
                    }
                    let ka = self.int_k(a).map(|k| k.1 as u32);
                    let kb = self.int_k(b).map(|k| k.1 as u32);
                    if let (Some(x), Some(y)) = (ka, kb) {
                        let r = match op_code {
                            37 => (x as i32).max(y as i32) as u32,
                            38 => (x as i32).min(y as i32) as u32,
                            _ => x.max(y),
                        };
                        return Some(self.k(ty, 32, u64::from(r)));
                    }
                    if op_code == 39 {
                        if kb == Some(0) {
                            return Some(a);
                        }
                        if ka == Some(0) {
                            return Some(b);
                        }
                        if kb == Some(u32::MAX) {
                            return Some(b);
                        }
                        if ka == Some(u32::MAX) {
                            return Some(a);
                        }
                    }
                }
                if fname == "dx.op.unary.i32"
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 30))
                    && let Some((32, k)) = self.int_k(args[1])
                {
                    return Some(self.k(ty, 32, u64::from((k as u32).reverse_bits())));
                }
                if fname == "dx.op.unaryBits.i32"
                    && args.len() == 2
                    && let Some((32, k)) = self.int_k(args[1])
                {
                    let k32 = k as u32;
                    match self.int_k(args[0]) {
                        Some((32, 31)) => return Some(self.k(ty, 32, u64::from(k32.count_ones()))),
                        Some((32, 32)) => {
                            let r = if k32 == 0 { u32::MAX } else { k32.trailing_zeros() };
                            return Some(self.k(ty, 32, u64::from(r)));
                        }
                        _ => {}
                    }
                }
                if (fname.starts_with("dx.op.quadOp.")
                    || fname.starts_with("dx.op.quadReadLaneAt.")
                    || fname.starts_with("dx.op.waveReadLaneFirst.")
                    || fname.starts_with("dx.op.waveReadLaneAt."))
                    && args.len() >= 2
                {
                    let val = args[1];
                    if matches!(val, V::Const(_))
                        && !self.is_undef(val)
                        && self.type_of(val) == ty
                    {
                        return Some(val);
                    }
                }
                let (a, b) = self.umin_args(f, args)?;
                if self.int_bits(ty) != Some(32) {
                    return None;
                }
                if a == b {
                    return Some(a);
                }
                let ka = self.int_k(a).map(|k| k.1 as u32);
                let kb = self.int_k(b).map(|k| k.1 as u32);
                if let (Some(x), Some(y)) = (ka, kb) {
                    return Some(self.k(ty, 32, u64::from(x.min(y))));
                }
                if kb == Some(0) {
                    return Some(b);
                }
                if ka == Some(0) {
                    return Some(a);
                }
                if let Some(k) = kb
                    && self.known_u32_max(a, 12) <= k
                {
                    return Some(a);
                }
                if let Some(k) = ka
                    && self.known_u32_max(b, 12) <= k
                {
                    return Some(b);
                }
                // UMin(UMin(x, const_a), const_b) -> UMin(x, min(const_a, const_b)).
                let inner_const = |m: &Self, v: V| -> Option<(V, u32)> {
                    let V::Inst(j) = v else { return None };
                    let Op::Call(jf, jargs) = &m.insts[j as usize].op else {
                        return None;
                    };
                    let (x, y) = m.umin_args(*jf, jargs)?;
                    if let Some((_, c)) = m.int_k(y) {
                        Some((x, c as u32))
                    } else if let Some((_, c)) = m.int_k(x) {
                        Some((y, c as u32))
                    } else {
                        None
                    }
                };
                if let Some(k) = kb
                    && let Some((x, kc)) = inner_const(self, a)
                    && k < kc
                {
                    if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                        args[1] = x;
                    }
                    *changed = true;
                    return None;
                }
                if let Some(k) = ka
                    && let Some((x, kc)) = inner_const(self, b)
                    && k < kc
                {
                    if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                        args[2] = x;
                    }
                    *changed = true;
                    return None;
                }
                None
            }
            _ => None,
        }
    }

    /// Whether a `dx.op.*` name and arguments represent a pure value-only math
    /// intrinsic safe to execute speculatively (never accesses descriptors,
    /// resources, inputs, memory, or neighbor quad lanes, and never traps on
    /// any bit pattern).
    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        let const_opcode = || match args.first() {
            Some(&V::Const(c)) => match self.consts.get(c as usize) {
                Some((_, Const::Int(op))) => Some(*op),
                _ => None,
            },
            _ => None,
        };
        match base {
            // Allow only pure per-lane math opcodes (6..=30); screen
            // derivatives (`DerivCoarseX/Y` = 83..=84, `DerivFineX/Y` = 85..=86)
            // read neighbor quad lanes and must not unwrap guarded operands.
            "unary" => matches!(const_opcode(), Some(6..=30)),
            // Allow only verified non-trapping `dx.op.binary` opcodes:
            // `FMax` (35), `FMin` (36), `IMax` (37), `IMin` (38), `UMax` (39), `UMin` (40).
            // Fail closed on any unknown or non-constant opcode.
            "binary" => matches!(const_opcode(), Some(35..=40)),
            "unaryBits"
            | "tertiary"
            | "quaternary"
            | "isSpecialFloat"
            | "legacyF16ToF32"
            | "legacyF32ToF16"
            | "bitcastI16toF16"
            | "bitcastF16toI16"
            | "makeDouble"
            | "splitDouble"
            | "dot2AddHalf"
            | "dot2"
            | "dot3"
            | "dot4" => true,
            _ => false,
        }
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Per function: whether a call can modify buffer memory (or synchronize
    /// across another thread's buffer write when the shader stores to any
    /// buffer).
    fn buffer_write_funcs(&self, any_store: bool) -> Vec<bool> {
        self.funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
                    || (any_store && name == "barrier")
            })
            .collect()
    }

    /// For each block `b`, whether a buffer write (or barrier in a
    /// buffer-writing shader) can execute along a CFG path reaching the entry
    /// of `b`.
    fn buffer_write_reaches_entry(&self, is_buf_write: &[bool]) -> Vec<bool> {
        let n = self.blocks.len();
        let mut reaches = vec![false; n];
        if !is_buf_write.iter().any(|&x| x) {
            return reaches;
        }
        let mut queue = std::collections::VecDeque::new();
        for blk in &self.blocks {
            let has_write = blk
                .body
                .iter()
                .any(|&i| matches!(self.insts[i as usize].op, Op::Call(f, _) if is_buf_write[f as usize]));
            if has_write {
                for &s in successors(blk.term).iter() {
                    if !reaches[s] {
                        reaches[s] = true;
                        queue.push_back(s);
                    }
                }
            }
        }
        while let Some(b) = queue.pop_front() {
            for &s in successors(self.blocks[b].term).iter() {
                if !reaches[s] {
                    reaches[s] = true;
                    queue.push_back(s);
                }
            }
        }
        reaches
    }

    /// Whether `handle` is annotated as a read-only SRV (`props0 & 0x1000 == 0`).
    fn is_readonly_srv_handle(&self, handle: V, annotate_fn: Option<u32>) -> bool {
        let Some(ann) = annotate_fn else { return false };
        let V::Inst(hi) = handle else { return false };
        let Op::Call(f, args) = &self.insts[hi as usize].op else {
            return false;
        };
        if *f != ann {
            return false;
        }
        let Some(&V::Const(pc)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[pc as usize].1 else {
            return false;
        };
        let Some(&f0) = fields.first() else { return false };
        let Const::Int(props0) = self.consts[f0 as usize].1 else {
            return false;
        };
        (props0 as u32 & 0x1000) == 0
    }

    /// Whether instruction `i` is a pure operation whose value is the same
    /// wherever it runs, and which does not trap on a value a branch
    /// excluded: [`HOIST`] moves the instructions a handle's index is made
    /// from above the branches that make it, so they run on paths that
    /// never reached them.
    fn hoistable_index(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, _, _) => false,
            // A shift by the width or more has no defined result.
            Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, amount) => self
                .int_k(*amount)
                .zip(self.int_bits(self.insts[i as usize].ty))
                .is_some_and(|((_, k), bits)| k < u64::from(bits)),
            Op::Bin(..) | Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match name {
                    // A constant row does not prove that the CBV is accessible
                    // above the branch or loop guard protecting the load.
                    name if name.starts_with("cbufferLoadLegacy") => false,
                    name if name.starts_with("createHandleForLib")
                        || name == "createHandleFromBinding" =>
                    {
                        true
                    }
                    // `IMax`, `IMin`, `UMax`, `UMin` (37-40): the clamps of
                    // a heap index.
                    "binary.i32" => args
                        .first()
                        .and_then(|&op| self.int_k(op))
                        .is_some_and(|(_, op)| matches!(op, 37..=40)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// [`HOIST`]: the [`HandleSig`] of `v`, looking through at most
    /// `rem_depth` instructions [`Self::hoistable_index`] takes.
    fn handle_sig(
        &self,
        v: V,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
        remaining: &mut usize,
    ) -> Option<HandleSig> {
        if let V::Inst(op) = v
            && rem_depth > 0
            && self.hoistable_index(op)
        {
            if let Some(cached) = &memo[op as usize] {
                *remaining = remaining.checked_sub(cached.nodes())?;
                return Some(cached.clone());
            }
            let sig = self.inst_handle_sig_bounded(op, rem_depth - 1, memo, remaining)?;
            memo[op as usize] = Some(sig.clone());
            return Some(sig);
        }
        *remaining = remaining.checked_sub(1)?;
        Some(match v {
            V::Global(g) => HandleSig::Global(g),
            V::Func(f) => HandleSig::Func(f),
            V::Const(c) => match self.int_k(v) {
                Some((bits, k)) => HandleSig::Int(bits, k),
                None => HandleSig::Const(c),
            },
            V::Inst(op) => HandleSig::Inst(op),
        })
    }

    /// [`HOIST`]: the [`HandleSig`] of instruction `i` itself.
    fn inst_handle_sig(
        &self,
        i: u32,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
    ) -> Option<HandleSig> {
        // A shared index DAG can expand exponentially even at a fixed recursion
        // depth. Charge cached subtrees too, before cloning them.
        self.inst_handle_sig_bounded(i, rem_depth, memo, &mut 256)
    }

    fn inst_handle_sig_bounded(
        &self,
        i: u32,
        rem_depth: u8,
        memo: &mut [Option<HandleSig>],
        remaining: &mut usize,
    ) -> Option<HandleSig> {
        *remaining = remaining.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let mut sa = self.handle_sig(*a, rem_depth, memo, remaining)?;
                let mut sb = self.handle_sig(*b, rem_depth, memo, remaining)?;
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                if commutes && sb < sa {
                    std::mem::swap(&mut sa, &mut sb);
                }
                HandleSig::Bin(*op as u8, inst.ty, Box::new(sa), Box::new(sb))
            }
            Op::Cast(op, a) => {
                let sa = self.handle_sig(*a, rem_depth, memo, remaining)?;
                HandleSig::Cast(*op as u8, inst.ty, Box::new(sa))
            }
            Op::Extract(a, n) => {
                let sa = self.handle_sig(*a, rem_depth, memo, remaining)?;
                HandleSig::Extract(Box::new(sa), *n)
            }
            Op::Call(f, args) => {
                let mut sargs = Vec::with_capacity(args.len());
                for &a in args {
                    sargs.push(self.handle_sig(a, rem_depth, memo, remaining)?);
                }
                HandleSig::Call(*f, sargs)
            }
            _ => return None,
        })
    }

    /// [`HOIST`]: the greatest dominator-tree depth of the blocks that make
    /// the values `v` is made from, looking through at most `rem_depth`
    /// instructions [`Self::hoistable_index`] takes (`None`: one is made in
    /// a block not reached).
    fn min_handle_depth(
        &self,
        v: V,
        rem_depth: u8,
        def_block: &[usize],
        depth: &[usize],
        memo: &mut [Option<Option<usize>>],
    ) -> Option<usize> {
        let V::Inst(op) = v else {
            return Some(0);
        };
        let b = def_block[op as usize];
        if b == usize::MAX {
            return None;
        }
        if rem_depth == 0 || !self.hoistable_index(op) {
            return Some(depth[b]);
        }
        if let Some(cached) = memo[op as usize] {
            return cached;
        }
        let mut need = Some(0usize);
        for_each_operand(&self.insts[op as usize].op, |child| {
            let Some(cur) = need else { return };
            need = self
                .min_handle_depth(child, rem_depth - 1, def_block, depth, memo)
                .map(|d| cur.max(d));
        });
        memo[op as usize] = Some(need);
        need
    }

    /// [`HOIST`]: moves a `dx.op.createHandleFromHeap` of a uniform index,
    /// its `dx.op.annotateHandle` and the instructions its index is made
    /// from (those [`Self::hoistable_index`] takes) up the dominator tree:
    /// out of the natural loops whose blocks make none of the values it is
    /// made from, and, where several blocks make the same handle, to their
    /// nearest common dominator. Returns whether anything moved.
    fn hoist_handles(&mut self) -> bool {
        if self.blocks.len() <= 1 {
            return false;
        }
        let Some(heap) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
        else {
            return false;
        };
        let heap = heap as u32;
        let annotate = self.funcs.iter().position(|f| f.name == "dx.op.annotateHandle");
        // A heap handle whose index is uniform (`nonUniformIndex` false).
        let uniform = |m: &Self, i: u32| {
            matches!(&m.insts[i as usize].op, Op::Call(f, args)
                if *f == heap && args.len() >= 4 && m.int_k(args[3]).is_some_and(|(_, k)| k == 0))
        };
        if !self
            .blocks
            .iter()
            .any(|b| b.body.iter().any(|&i| uniform(self, i)))
        {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut depth = vec![0usize; n];
        let mut stack = vec![0usize];
        while let Some(b) = stack.pop() {
            for &c in &tree.children[b] {
                depth[c] = depth[b] + 1;
                stack.push(c);
            }
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        // Natural loops: per header, the blocks of its back edges' loops.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut lstack = vec![b];
                while let Some(x) = lstack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        lstack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };

        let mut handles: Vec<(u32, usize, HandleSig)> = Vec::new();
        let mut groups: FxHashMap<HandleSig, usize> = FxHashMap::default();
        let mut sig_memo: Vec<Option<HandleSig>> = vec![None; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if uniform(self, i)
                    && let Some(sig) = self.inst_handle_sig(i, 16, &mut sig_memo)
                {
                    groups
                        .entry(sig.clone())
                        .and_modify(|dom| *dom = common(*dom, b))
                        .or_insert(b);
                    handles.push((i, b, sig));
                }
            }
        }
        if handles.is_empty() {
            return false;
        }

        let mut depth_memo: Vec<Option<Option<usize>>> = vec![None; self.insts.len()];
        let handle_min_depth = |h: u32, memo: &mut [Option<Option<usize>>]| -> Option<usize> {
            let mut need = Some(0usize);
            for_each_operand(&self.insts[h as usize].op, |child| {
                let Some(cur) = need else { return };
                need = self
                    .min_handle_depth(child, 16, &def_block, &depth, memo)
                    .map(|d| cur.max(d));
            });
            need
        };

        // Per instruction: the block it is to move to, the shallowest so far.
        let mut goals: Vec<Option<usize>> = vec![None; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let tighten = |goals: &mut [Option<usize>], inst: u32, cand: usize| -> bool {
            match goals[inst as usize] {
                Some(old) if depth[cand] >= depth[old] => false,
                _ => {
                    goals[inst as usize] = Some(cand);
                    true
                }
            }
        };

        for (h, b, sig) in handles {
            let Some(min_d) = handle_min_depth(h, &mut depth_memo) else {
                continue;
            };
            let mut goal: Option<usize> = None;
            // The same handle made in other blocks: their common dominator,
            // where every value it is made from is already made.
            if let Some(&lca) = groups.get(&sig)
                && min_d <= depth[lca]
                && depth[lca] < depth[b]
            {
                goal = Some(lca);
            }
            // Out of every loop whose blocks make none of its values.
            for (header, in_loop) in &loops {
                if !in_loop[b] || *header == 0 {
                    continue;
                }
                let exit_dom = tree.idom[*header];
                if exit_dom != usize::MAX
                    && min_d <= depth[exit_dom]
                    && depth[exit_dom] < depth[b]
                    && goal.is_none_or(|g| depth[exit_dom] < depth[g])
                {
                    goal = Some(exit_dom);
                }
            }
            if let Some(g) = goal
                && tighten(&mut goals, h, g)
            {
                work.push(h);
            }
        }
        if work.is_empty() {
            return false;
        }
        // A moved handle's annotation goes with it.
        if let Some(annotate) = annotate {
            for &b in &tree.order {
                for &i in &self.blocks[b].body {
                    if let Op::Call(f, args) = &self.insts[i as usize].op
                        && *f as usize == annotate
                        && let Some(&V::Inst(h)) = args.get(1)
                        && let Some(g) = goals[h as usize]
                    {
                        tighten(&mut goals, i, g);
                    }
                }
            }
        }
        // And the instructions its index is made from.
        while let Some(i) = work.pop() {
            let Some(g) = goals[i as usize] else { continue };
            for_each_operand(&self.insts[i as usize].op, |v| {
                let V::Inst(op) = v else { return };
                if def_block[op as usize] == usize::MAX || !self.hoistable_index(op) {
                    return;
                }
                if tighten(&mut goals, op, g) {
                    work.push(op);
                }
            });
        }
        // Dominators first, each block's body in order: an operand moves to
        // its block before the instruction that reads it. An instruction
        // goes no higher than the deepest block an operand of it is made in.
        let mut moved = false;
        for &b in &tree.order {
            if b == 0 {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                let Some(mut target) = goals[i as usize] else {
                    kept.push(i);
                    continue;
                };
                let mut ok = true;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let V::Inst(op) = v else { return };
                    match def_block[op as usize] {
                        usize::MAX => ok = false,
                        ob if depth[ob] > depth[target] => target = ob,
                        _ => {}
                    }
                });
                if !ok
                    || target == b
                    || depth[target] >= depth[b]
                    || !dominates(&tree.idom, target, b)
                {
                    kept.push(i);
                    continue;
                }
                self.blocks[target].body.push(i);
                def_block[i as usize] = target;
                moved = true;
            }
            self.blocks[b].body = kept;
        }
        moved
    }

    /// [`LICM`]: whether `p` points into a constant table, through any chain
    /// of GEPs.
    fn in_constant_table(&self, mut p: V) -> bool {
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => return self.globals[g as usize].init.is_some(),
                V::Inst(i) => match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = *base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// [`LICM`]: whether `p` points at a scalar of type `ty` in a constant
    /// table through GEPs of constant indices, each inside the array or
    /// structure it indexes: a read of it cannot fault wherever it runs.
    fn in_bounds_constant(&self, mut p: V, ty: Ty) -> bool {
        // The GEPs from the pointer back to the table: (source element
        // type, result type, indices).
        let mut hops: Vec<(Ty, Ty, &[V])> = Vec::new();
        let mut table = None;
        for _ in 0..=self.insts.len() {
            match p {
                V::Global(g) => {
                    table = Some(g);
                    break;
                }
                V::Inst(i) => {
                    let Op::Gep(source, base, idx) = &self.insts[i as usize].op else {
                        return false;
                    };
                    hops.push((*source, self.insts[i as usize].ty, idx));
                    p = *base;
                }
                _ => return false,
            }
        }
        let Some(g) = table else { return false };
        let global = &self.globals[g as usize];
        if global.init.is_none() {
            return false;
        }
        let mut cur = global.ty;
        // Where the pointer is within the array it points into, if it
        // points into one, and that array's length.
        let mut at: Option<(i128, u32)> = None;
        for (source, result, idx) in hops.into_iter().rev() {
            if source != cur || idx.is_empty() {
                return false;
            }
            let mut k = Vec::with_capacity(idx.len());
            for &ix in idx {
                match self.int_k(ix) {
                    Some((bits, x)) if bits != 0 => k.push(i128::from(signed(bits, x))),
                    _ => return false,
                }
            }
            // The first index steps over whole elements of the array the
            // pointer is in (none at the table itself).
            if k[0] != 0 {
                let Some((pos, len)) = &mut at else { return false };
                *pos += k[0];
                if *pos < 0 || *pos >= i128::from(*len) {
                    return false;
                }
            }
            for &s in &k[1..] {
                match &self.types[cur.0 as usize] {
                    TypeDef::Array(len, elem) if (0..i128::from(*len)).contains(&s) => {
                        at = Some((s, *len));
                        cur = *elem;
                    }
                    TypeDef::Struct(_, fields) if (0..fields.len() as i128).contains(&s) => {
                        at = None;
                        cur = fields[s as usize];
                    }
                    _ => return false,
                }
            }
            if !matches!(self.types[result.0 as usize], TypeDef::Ptr(to, space)
                if to == cur && space == global.space)
            {
                return false;
            }
        }
        cur == ty
            && matches!(
                self.types[cur.0 as usize],
                TypeDef::Int(_) | TypeDef::Float | TypeDef::Double | TypeDef::Ptr(..)
            )
    }

    /// [`LICM`]: whether `h` is a handle of a view the program cannot write
    /// through (a shader resource or constant buffer view), and not one of
    /// the title's memory ([`SLOT_MEMORY`]).
    fn read_only_handle(&self, h: V) -> bool {
        let V::Inst(id) = h else { return false };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return false;
        };
        let field = |c: V, n: usize| match c {
            V::Const(c) => match &self.consts[c as usize].1 {
                Const::Aggregate(fields) => {
                    fields.get(n).and_then(|&x| self.int_k(V::Const(x))).map(|(_, x)| x)
                }
                _ => None,
            },
            _ => None,
        };
        match self.funcs[*f as usize].name.as_str() {
            // Resource properties: the kind in bits 0-7 (1-13: textures,
            // buffers, constant buffers), bits 12-14 a view written through.
            "dx.op.annotateHandle" => {
                let (Some(&inner), Some(&props)) = (args.get(1), args.get(2)) else {
                    return false;
                };
                if !field(props, 0).is_some_and(|k| k & 0x7000 == 0 && (1..=13).contains(&(k & 0xff)))
                {
                    return false;
                }
                match inner {
                    V::Inst(i) if matches!(&self.insts[i as usize].op, Op::Call(g, _)
                        if self.funcs[*g as usize].name == "dx.op.createHandleFromBinding") =>
                    {
                        self.read_only_handle(inner)
                    }
                    // Reject heap handles (`createHandleFromHeap`) and other dynamic
                    // sources conservatively: a heap SRV can alias a writable UAV.
                    _ => false,
                }
            }
            // The binding: (first, last, space, class), class 0 an SRV and 2
            // a CBV.
            "dx.op.createHandleFromBinding" => {
                let Some(&bind) = args.get(1) else { return false };
                let memory = u64::from(SLOT_MEMORY);
                matches!(field(bind, 3), Some(0 | 2))
                    && !(field(bind, 2) == Some(u64::from(ROOT_CBV_SPACE))
                        && field(bind, 0).is_some_and(|first| first <= memory)
                        && field(bind, 1).is_some_and(|last| memory <= last))
            }
            _ => false,
        }
    }

    /// [`LICM`]: whether instruction `i` of a loop may move out of it, its
    /// operands computed before the loop. `every`: every entry into the loop
    /// runs it; `writes`: the loop writes memory or ends a lane's run.
    fn can_hoist(&self, effects: &[Effect], i: u32, every: bool, writes: bool) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            // Division faults (or is undefined) by 0, and a signed one of
            // the least value by -1, which a branch may have excluded.
            Op::Bin(Bin::UDiv | Bin::URem, _, d) => self.int_k(*d).is_some_and(|(_, k)| k != 0),
            Op::Bin(Bin::SDiv, _, d) => {
                self.int_k(*d).is_some_and(|(bits, k)| k != 0 && signed(bits, k) != -1)
            }
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => true,
            Op::Load(p) => {
                self.in_constant_table(*p) && (every || self.in_bounds_constant(*p, inst.ty))
            }
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                match effects[*f as usize] {
                    Effect::Pure => {
                        every
                            || matches!(
                                name.split('.').next().unwrap_or(name),
                                "unary"
                                    | "unaryBits"
                                    | "binary"
                                    | "tertiary"
                                    | "quaternary"
                                    | "isSpecialFloat"
                                    | "legacyF16ToF32"
                                    | "legacyF32ToF16"
                                    | "bitcastI16toF16"
                                    | "bitcastF16toI16"
                                    | "makeDouble"
                                    | "splitDouble"
                                    | "dot2AddHalf"
                                    | "dot2"
                                    | "dot3"
                                    | "dot4"
                            )
                    }
                    // Memory only the loop could change.
                    Effect::Reads => {
                        every
                            && !writes
                            && (name.starts_with("cbufferLoad")
                                || ((name.starts_with("rawBufferLoad")
                                    || name.starts_with("bufferLoad")
                                    || name.starts_with("textureLoad"))
                                    && args.get(1).is_some_and(|&h| self.read_only_handle(h))))
                    }
                    Effect::Lanes | Effect::Writes => false,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => false,
        }
    }

    /// The natural loops, innermost (smallest) first; none headed by the
    /// entry, which no block can run before.
    fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let n = self.blocks.len();
        let mut latches = vec![Vec::new(); n];
        for &b in &tree.order {
            for &s in successors(self.blocks[b].term).iter() {
                if s != 0 && dominates(&tree.idom, s, b) {
                    latches[s].push(b);
                }
            }
        }
        let mut loops = Vec::new();
        for (header, latches) in latches.into_iter().enumerate() {
            if latches.is_empty() {
                continue;
            }
            let mut in_loop = vec![false; n];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let size = in_loop.iter().filter(|&&x| x).count();
            loops.push(NaturalLoop { header, in_loop, size });
        }
        loops.sort_by_key(|l| (l.size, l.header));
        loops
    }

    /// [`LICM`]: a block of its own on the edge from `entry` (a conditional
    /// branch) into loop `cur`'s header, with the tree and the loops brought
    /// up to date.
    fn split_preheader(
        &mut self,
        entry: usize,
        header: usize,
        tree: &mut Tree,
        loops: &mut [NaturalLoop],
        cur: usize,
    ) -> usize {
        let ph = self.new_block();
        self.blocks[ph].term = Some(Term::Br(header));
        let Some(Term::CondBr(c, t, f)) = self.blocks[entry].term else {
            unreachable!("a preheader is split off a conditional branch only");
        };
        let t = if t == header { ph } else { t };
        let f = if f == header { ph } else { f };
        self.blocks[entry].term = Some(Term::CondBr(c, t, f));
        for n in 0..self.blocks[header].phis.len() {
            let p = self.blocks[header].phis[n];
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                for (_, from) in incoming {
                    if *from == entry {
                        *from = ph;
                    }
                }
            }
        }
        tree.idom.push(entry);
        tree.idom[header] = ph;
        tree.depth.push(tree.depth[entry] + 1);
        tree.preds.push(vec![entry]);
        for p in &mut tree.preds[header] {
            if *p == entry {
                *p = ph;
            }
        }
        tree.children.push(vec![header]);
        for c in &mut tree.children[entry] {
            if *c == header {
                *c = ph;
            }
        }
        if let Some(pos) = tree.order.iter().position(|&b| b == header) {
            tree.order.insert(pos, ph);
        }
        // In the loops around both ends of the edge.
        for (k, l) in loops.iter_mut().enumerate() {
            let outer = k != cur && l.in_loop[entry] && l.in_loop[header];
            l.in_loop.push(outer);
            l.size += usize::from(outer);
        }
        ph
    }

    /// [`LICM`]: moves the instructions of each natural loop (innermost
    /// first) whose operands are computed before the loop to a block run
    /// once just before its header. `cheap`: per header, the cheap
    /// instructions moved so far ([`LICM_CHEAP`]). `None` when the module
    /// has no loop; else whether anything moved.
    fn licm(&mut self, effects: &[Effect], cheap: &mut FxHashMap<usize, usize>) -> Option<bool> {
        if self.blocks.is_empty() {
            return None;
        }
        let mut tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if loops.is_empty() {
            return None;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let ends_run = |m: &Self, i: u32| {
            matches!(m.insts[i as usize].op, Op::Call(f, _)
                if effects[f as usize] == Effect::Writes && may_end_lane(&m.funcs[f as usize]))
        };
        let mut moved = false;
        for cur in 0..loops.len() {
            let header = loops[cur].header;
            let mut outside = tree.preds[header].iter().copied().filter(|&p| !loops[cur].in_loop[p]);
            let (Some(entry), None) = (outside.next(), outside.next()) else {
                continue;
            };
            let mut preheader = match self.blocks[entry].term {
                Some(Term::Br(_)) => Some(entry),
                Some(Term::CondBr(_, t, f)) if (t == header) != (f == header) => None,
                _ => continue,
            };
            // The blocks every entry into the loop runs: the header and the
            // blocks of one way in it falls through to, up to a call that
            // may end the lane's run.
            let mut every = vec![false; self.blocks.len()];
            let mut b = header;
            while !every[b] {
                every[b] = true;
                if self.blocks[b].body.iter().any(|&i| ends_run(self, i)) {
                    break;
                }
                match self.blocks[b].term {
                    Some(Term::Br(next)) if loops[cur].in_loop[next] && tree.preds[next] == [b] => {
                        b = next;
                    }
                    _ => break,
                }
            }
            let blocks: Vec<usize> =
                tree.order.iter().copied().filter(|&b| loops[cur].in_loop[b]).collect();
            let writes = blocks.iter().any(|&b| {
                self.blocks[b].body.iter().any(|&i| match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                })
            });
            let cheap = cheap.entry(header).or_insert(0);
            loop {
                let mut round = false;
                for &b in &blocks {
                    let mut runs = every[b];
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        if ends_run(self, i) {
                            runs = false;
                        }
                        let costly = matches!(self.insts[i as usize].op, Op::Call(..) | Op::Load(..));
                        // The operands' blocks come before the loop and
                        // above the block the instruction moves to.
                        let above = preheader.unwrap_or(entry);
                        let mut invariant = true;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(op) = v {
                                let d = def_block[op as usize];
                                if d == usize::MAX
                                    || loops[cur].in_loop[d]
                                    || !dominates(&tree.idom, d, above)
                                {
                                    invariant = false;
                                }
                            }
                        });
                        if !(invariant
                            && (costly || *cheap < LICM_CHEAP)
                            && self.can_hoist(effects, i, runs, writes))
                        {
                            kept.push(i);
                            continue;
                        }
                        if !costly {
                            *cheap += 1;
                        }
                        let ph = match preheader {
                            Some(ph) => ph,
                            None => {
                                let ph =
                                    self.split_preheader(entry, header, &mut tree, &mut loops, cur);
                                preheader = Some(ph);
                                ph
                            }
                        };
                        self.blocks[ph].body.push(i);
                        def_block[i as usize] = ph;
                        round = true;
                        moved = true;
                    }
                    self.blocks[b].body = kept;
                }
                if !round {
                    break;
                }
            }
        }
        Some(moved)
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_MEMORY, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// Extracts `((func_id, handle, index, elem_off), mask)` from a
    /// `dx.op.rawBufferLoad.*` (opcode 139) call with a valid constant mask `1..=15`.
    fn raw_buf_load_info(&self, i: u32, raw_buf_load_fn: &[bool]) -> Option<((u32, V, V, V), u8)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_buf_load_fn[*f as usize] {
            return None;
        }
        let mask = self.raw_load_mask(args)?;
        Some(((*f, args[1], args[2], args[3]), mask))
    }

    fn raw_load_mask(&self, args: &[V]) -> Option<u8> {
        if args.len() != 6 || self.int_k(args[0]) != Some((32, 139)) {
            return None;
        }
        let (_, m) = self.int_k(args[4])?;
        let mask = u8::try_from(m).ok()?;
        (1..=15).contains(&mask).then_some(mask)
    }

    /// Per instruction: how the handles `createHandleFromHeap` makes with it as their index
    /// take it, [`UNIFORM_INDEX`] and [`NON_UNIFORM_INDEX`] (0: none does).
    ///
    /// A buffer's size query gets a handle of its own with a non-uniform index (the lowering's
    /// `size_view_handle`: AMD's `amdxc64` crashes, null read at 0x8, when a `getDimensions`
    /// shares a uniform heap handle with the buffer's loads). Its index is computed apart from
    /// the loads' handle's, the same way: one value for both, after a merge of the two, crashes
    /// the same compiler again (22 compute programs of the title on an RX 9070 XT, 25.x
    /// drivers). [`Self::merge`] keeps two such indices apart, unless one of them indexes both
    /// kinds already.
    fn heap_index_kinds(&self) -> Vec<u8> {
        let mut kinds = vec![0u8; self.insts.len()];
        for inst in &self.insts {
            let Op::Call(f, args) = &inst.op else { continue };
            if !self.funcs[*f as usize].name.starts_with("dx.op.createHandleFromHeap") {
                continue;
            }
            // (opcode, index, samplerHeap, nonUniformIndex)
            let (Some(&V::Inst(index)), Some(&flag)) = (args.get(1), args.get(3)) else {
                continue;
            };
            kinds[index as usize] |= match self.int_k(flag) {
                Some((_, 0)) => UNIFORM_INDEX,
                _ => NON_UNIFORM_INDEX,
            };
        }
        kinds
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree (`tree`, made here when the caller has none). Returns whether anything
    /// changed.
    fn merge(&mut self, passes: u32, effects: &[Effect], tree: &mut Option<Tree>) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let mut index_kinds = self.heap_index_kinds();
        // Two values that index handles of different kinds stay two (see
        // `heap_index_kinds`): a merge must not make one value index both
        // kinds where neither did. Where one of the two indexes both kinds
        // already, the merge makes no new such value, and equal values of
        // either kind all join it. The lowering makes each handle's index
        // anew, so no value it makes indexes both kinds.
        let kinds_apart = |kinds: &[u8], i: u32, first: V| {
            let V::Inst(f) = first else { return false };
            let (a, b) = (kinds[i as usize], kinds[f as usize]);
            a != 0 && b != 0 && a | b != a && a | b != b
        };
        // A value kept apart from the first of its key (by kind, above) is the
        // first of its own kind for that key: later equal values of that kind
        // merge into it rather than each staying apart. One map for `known`
        // (undone as the walk leaves a block, like `known`), one for the
        // block's reads and one for its joins (both cleared with theirs).
        let mut alt_known: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let mut alt_known_undo: Vec<(u32, u8)> = Vec::new();
        let mut alt_read: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let mut alt_joins: FxHashMap<(u32, u8), u32> = FxHashMap::default();
        let tree = &*tree.get_or_insert_with(|| self.dominator_tree());
        let discard_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.discard")
            .map(|i| i as u32);
        let helper_lane_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.isHelperLane.i1")
            .map(|i| i as u32);
        let discard_reaches = if helper_lane_fn.is_some() {
            self.discard_reaches_entry(discard_fn)
        } else {
            Vec::new()
        };
        let any_buf_store = passes & FIXED != 0 && self.stores_to_buffers();
        let is_buf_write = if any_buf_store {
            self.buffer_write_funcs(true)
        } else {
            Vec::new()
        };
        let buf_write_reaches = if any_buf_store {
            self.buffer_write_reaches_entry(&is_buf_write)
        } else {
            Vec::new()
        };
        let fixed = (passes & FIXED != 0).then(|| (any_buf_store, self.fixed_funcs()));
        let raw_buf_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("rawBufferLoad.")
            })
            .collect();
        let has_raw_load = raw_buf_load_fn.iter().any(|&x| x);
        // A narrower `rawBufferLoad` may reuse an earlier wider-mask load only
        // when it has no `extractvalue(..., 4)` (residency/OOB status) or
        // non-extract use, because OOB status can differ across widths.
        let raw_load_unsafe_narrow: Vec<bool> = if has_raw_load {
            let mut flags = vec![false; self.insts.len()];
            for blk in &self.blocks {
                for &u in blk.phis.iter().chain(&blk.body) {
                    match &self.insts[u as usize].op {
                        Op::Extract(V::Inst(src), lane) => {
                            if *lane >= 4 {
                                flags[*src as usize] = true;
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(src) = v {
                                    flags[src as usize] = true;
                                }
                            });
                        }
                    }
                }
                if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                    flags[src as usize] = true;
                }
            }
            flags
        } else {
            Vec::new()
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            // FOLD must preserve the same uniform/non-uniform distinction as REUSE.
                            if kinds_apart(&index_kinds, p, v) {
                                continue;
                            }
                            if let V::Inst(i) = v {
                                // The phi may be the only source of this kind.
                                index_kinds[i as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        let mut known_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut known_raw_undo: Vec<((u32, V, V, V), Option<(u8, u32)>)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut read_raw: FxHashMap<(u32, V, V, V), (u8, u32)> = FxHashMap::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let mut discarded: Vec<V> = Vec::new();
        // (the keys of `joins` taken back for the next block's: it is only looked up in)
        let mut key: Vec<(usize, V)> = Vec::new();
        let mut spare_keys: Vec<Vec<(usize, V)>> = Vec::new();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, raw_mark, bits_mark, cmp_mark, alt_mark, discard_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for (key, prev) in known_raw_undo.drain(raw_mark..).rev() {
                        match prev {
                            Some(val) => {
                                known_raw.insert(key, val);
                            }
                            None => {
                                known_raw.remove(&key);
                            }
                        }
                    }
                    for key in alt_known_undo.drain(alt_mark..) {
                        alt_known.remove(&key);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    discarded.truncate(discard_mark);
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let raw_mark = known_raw_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let discard_mark = discarded.len();
            let alt_mark = alt_known_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, 32);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            read_raw.clear();
            alt_read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                spare_keys.extend(joins.drain().map(|(k, _)| k));
                alt_joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    key.clear();
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) if !kinds_apart(&index_kinds, p, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[p as usize];
                            }
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        Some(&first) => {
                            // Apart by kind: the first of this kind, if any.
                            let V::Inst(f) = first else { unreachable!() };
                            let slot = (f, index_kinds[p as usize]);
                            match alt_joins.get(&slot) {
                                Some(&r) => {
                                    repl[p as usize] = Some(V::Inst(r));
                                    changed = true;
                                }
                                None => {
                                    alt_joins.insert(slot, p);
                                }
                            }
                        }
                        None => {
                            let next = spare_keys.pop().unwrap_or_default();
                            joins.insert(std::mem::replace(&mut key, next), V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            let mut block_had_discard = false;
            let mut block_had_buf_write = false;
            let mut last_helper: Option<u32> = None;
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                // Deduplicate identical `dx.op.discard(cond)` in the same or dominated block
                // and fold away `dx.op.discard(false)` no-ops.
                if let Some(dfn) = discard_fn
                    && let Op::Call(f, args) = &self.insts[i as usize].op
                    && *f == dfn
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 82))
                {
                    let cond = args[1];
                    if (passes & FOLD != 0 && self.int_k(cond) == Some((1, 0)))
                        || (passes & REUSE != 0
                            && (discarded.contains(&cond) || discarded.contains(&yes)))
                    {
                        changed = true;
                        continue;
                    }
                    discarded.push(cond);
                    block_had_discard = true;
                    last_helper = None;
                    read.clear();
                    read_raw.clear();
                    kept.push(i);
                    continue;
                }
                // `dx.op.isHelperLane.i1()` can only change across `dx.op.discard`:
                // before any reachable discard it is globally pure across blocks, and
                // between discards in the same block it is unchanged across stores/ops.
                let is_helper_call = helper_lane_fn.is_some_and(|hfn| {
                    matches!(
                        &self.insts[i as usize].op,
                        Op::Call(f, args) if *f == hfn && args.len() == 1 && self.int_k(args[0]) == Some((32, 221))
                    )
                });
                if is_helper_call {
                    let pre_discard = !discard_reaches[b] && !block_had_discard;
                    if pre_discard && passes & REUSE != 0 {
                        match known.get_or_insert(&self.insts, &self.types, i) {
                            Lookup::Hit(first) => {
                                repl[i as usize] = Some(first);
                                changed = true;
                                continue;
                            }
                            Lookup::Inserted(hash) => known_undo.push((hash, i)),
                            Lookup::Unkeyable => {}
                        }
                        last_helper = Some(i);
                        kept.push(i);
                        continue;
                    } else if passes & LOADS != 0 {
                        if let Some(prev) = last_helper {
                            repl[i as usize] = Some(V::Inst(prev));
                            changed = true;
                            continue;
                        }
                        last_helper = Some(i);
                        kept.push(i);
                        continue;
                    }
                }
                let class = self.class(effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.as_ref().is_some_and(|(any_store, ff)| {
                        let pre_write = !*any_store
                            || (!buf_write_reaches[b] && !block_had_buf_write);
                        self.fixed_read(i, pre_write, ff)
                    }),
                    _ => false,
                };
                let raw_info = if has_raw_load && class == Effect::Reads {
                    self.raw_buf_load_info(i, &raw_buf_load_fn)
                } else {
                    None
                };
                if unchanging {
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = known_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) if !kinds_apart(&index_kinds, i, first) => {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Hit(first) => {
                            // Apart by kind: the first of this kind, if any.
                            let V::Inst(f) = first else { unreachable!() };
                            let slot = (f, index_kinds[i as usize]);
                            if let Some(&r) = alt_known.get(&slot) {
                                repl[i as usize] = Some(V::Inst(r));
                                changed = true;
                                continue;
                            }
                            alt_known.insert(slot, i);
                            alt_known_undo.push(slot);
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = known_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            known_raw.insert(rkey, (cur_mask, i));
                            known_raw_undo.push((rkey, prev));
                        }
                    }
                } else if passes & LOADS != 0 && matches!(class, Effect::Reads | Effect::Lanes) {
                    // Reads of memory, and wave operations (the same lanes run
                    // the whole block): the block's own earlier one.
                    if let Some((rkey, cur_mask)) = raw_info
                        && let Some(&(prev_mask, prev_id)) = read_raw.get(&rkey)
                        && (prev_mask & cur_mask) == cur_mask
                        && (prev_mask == cur_mask || !raw_load_unsafe_narrow[i as usize])
                    {
                        repl[i as usize] = Some(V::Inst(prev_id));
                        changed = true;
                        continue;
                    }
                    if let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i) {
                        if !kinds_apart(&index_kinds, i, first) {
                            if let V::Inst(f) = first {
                                index_kinds[f as usize] |= index_kinds[i as usize];
                            }
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        // Apart by kind: the first of this kind, if any.
                        let V::Inst(f) = first else { unreachable!() };
                        let slot = (f, index_kinds[i as usize]);
                        if let Some(&r) = alt_read.get(&slot) {
                            repl[i as usize] = Some(V::Inst(r));
                            changed = true;
                            continue;
                        }
                        alt_read.insert(slot, i);
                    }
                    if let Some((rkey, cur_mask)) = raw_info {
                        let prev = read_raw.get(&rkey).copied();
                        if prev.is_none_or(|(pm, _)| cur_mask.count_ones() > pm.count_ones()) {
                            read_raw.insert(rkey, (cur_mask, i));
                        }
                    }
                }
                if class == Effect::Writes {
                    if any_buf_store
                        && matches!(self.insts[i as usize].op, Op::Call(f, _) if is_buf_write[f as usize])
                    {
                        block_had_buf_write = true;
                    }
                    read.clear();
                    read_raw.clear();
                    alt_read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, mut t, mut f)) = self.blocks[b].term {
                let mut c = resolve(&repl, c);
                if has_bits {
                    c = known_bit(&facts.bits, c);
                }
                if passes & FOLD != 0 {
                    while let Some(inner_c) = self.is_i1_not(c) {
                        let next_c = resolve(&repl, inner_c);
                        let next_c = if has_bits {
                            known_bit(&facts.bits, next_c)
                        } else {
                            next_c
                        };
                        if next_c == c {
                            break;
                        }
                        c = next_c;
                        std::mem::swap(&mut t, &mut f);
                        changed = true;
                    }
                }
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(
                known_mark,
                raw_mark,
                bits_mark,
                cmp_mark,
                alt_mark,
                discard_mark,
            ));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Dominator-based Loop-Invariant Code Motion (LICM): hoists live,
    /// non-speculative loop-invariant pure operations and [`FIXED`] table/buffer
    /// loads from blocks guaranteed to execute on loop entry (`header` and
    /// unconditional post-merge blocks before any exit, back-edge, inner loop,
    /// or `dx.op.discard`) into a guaranteed-entry preheader.
    ///
    /// Safety invariants:
    /// - Never hoists memory loads (`rawBufferLoad`/`bufferLoad`/`textureLoad`)
    ///   or `createHandleFromHeap` from conditional blocks inside the loop.
    /// - Never hoists `NonUniformResourceIndex` handles (`nonuniform != false`)
    ///   out of waterfall loops.
    /// - Never hoists `Effect::Lanes` (wave/quad/phi), `Effect::Writes`, or
    ///   pixel derivatives (`dx.op.unary.f32` opcodes 83..=86).
    /// - Never hoists past a `dx.op.discard` within a block.
    fn licm_reuse(&mut self, passes: u32, effects: &[Effect]) -> bool {
        let n = self.blocks.len();
        if n < 2 {
            return false;
        }
        let tree = self.dominator_tree();

        let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut headers: Vec<usize> = Vec::new();
        let mut is_header = vec![false; n];
        for &h in &tree.order {
            for &u in &tree.preds[h] {
                if tree.dominates(h, u) {
                    latches[h].push(u);
                }
            }
            if !latches[h].is_empty() {
                latches[h].sort_unstable();
                latches[h].dedup();
                is_header[h] = true;
                headers.push(h);
            }
        }
        if headers.is_empty() {
            return false;
        }

        let any_buf_store = passes & FIXED != 0 && self.stores_to_buffers();
        let is_buf_write = if any_buf_store {
            self.buffer_write_funcs(true)
        } else {
            Vec::new()
        };
        let fixed = (passes & FIXED != 0).then(|| self.fixed_funcs());
        let raw_buf_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("rawBufferLoad.")
            })
            .collect();
        let mut heap_fn = None;
        let mut bind_fn = None;
        let mut discard_fn = None;
        let mut unary_f32_fn = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            match f.name.as_str() {
                "dx.op.createHandleFromHeap" => heap_fn = Some(idx as u32),
                "dx.op.createHandleFromBinding" => bind_fn = Some(idx as u32),
                "dx.op.discard" => discard_fn = Some(idx as u32),
                "dx.op.unary.f32" => unary_f32_fn = Some(idx as u32),
                _ => {}
            }
        }

        let n_insts = self.insts.len();
        let mut def_block = vec![usize::MAX; n_insts];
        let mut has_discard = vec![false; n];
        let mut live = vec![false; n_insts];
        let mut live_work: Vec<u32> = Vec::new();
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
                if let Some(df) = discard_fn
                    && matches!(self.insts[id as usize].op, Op::Call(f, _) if f == df)
                {
                    has_discard[b] = true;
                }
                if self.has_effect(effects, id) && !live[id as usize] {
                    live[id as usize] = true;
                    live_work.push(id);
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && !live[c as usize]
            {
                live[c as usize] = true;
                live_work.push(c);
            }
        }
        while let Some(id) = live_work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && !live[src as usize]
                {
                    live[src as usize] = true;
                    live_work.push(src);
                }
            });
        }

        #[allow(clippy::too_many_arguments)]
        fn can_avoid(
            blocks: &[super::Block],
            u: usize,
            h: usize,
            target: usize,
            in_loop: &[bool],
            is_header: &[bool],
            has_discard: &[bool],
            state: &mut [u8],
        ) -> bool {
            if u == target {
                return false;
            }
            if has_discard[u] {
                return true;
            }
            let Some(term) = blocks[u].term else {
                return true;
            };
            if matches!(term, Term::Ret) {
                return true;
            }
            state[u] = 1;
            for &s in successors(Some(term)).iter() {
                if !in_loop[s] || s == h || is_header[s] {
                    state[u] = 2;
                    return true;
                }
                if s == target {
                    continue;
                }
                if state[s] == 1 {
                    state[u] = 2;
                    return true;
                }
                if state[s] == 0
                    && can_avoid(blocks, s, h, target, in_loop, is_header, has_discard, state)
                {
                    state[u] = 2;
                    return true;
                }
            }
            state[u] = 2;
            false
        }

        enum Preheader {
            Existing(usize),
            SplitCond(usize),
        }

        let mut any_changed = false;
        let mut in_loop = vec![false; n];
        let mut dfs_stack: Vec<usize> = Vec::new();
        let mut state = vec![0u8; n];
        let mut hoisted_flag = vec![false; n_insts];

        // Process innermost loops first (reverse RPO) so instructions hoisted
        // from an inner loop into its preheader can hoist out of outer loops too.
        for &h in headers.iter().rev() {
            if h == 0 {
                continue;
            }
            in_loop.fill(false);
            in_loop[h] = true;
            dfs_stack.clear();
            for &u in &latches[h] {
                if !in_loop[u] {
                    in_loop[u] = true;
                    dfs_stack.push(u);
                }
            }
            while let Some(cur) = dfs_stack.pop() {
                for &pr in &tree.preds[cur] {
                    if !in_loop[pr] {
                        in_loop[pr] = true;
                        dfs_stack.push(pr);
                    }
                }
            }

            let mut outside_preds: Vec<usize> = tree.preds[h]
                .iter()
                .copied()
                .filter(|&p| !in_loop[p])
                .collect();
            outside_preds.sort_unstable();
            outside_preds.dedup();
            if outside_preds.len() != 1 {
                continue;
            }
            let pre = outside_preds[0];
            if pre == h || !tree.dominates(pre, h) {
                continue;
            }
            let preheader = match self.blocks[pre].term {
                Some(Term::Br(t)) if t == h => Preheader::Existing(pre),
                Some(Term::CondBr(_, a, b)) if (a == h) != (b == h) => Preheader::SplitCond(pre),
                _ => continue,
            };

            let loop_blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| in_loop[b]).collect();
            let loop_has_buf_write = any_buf_store
                && loop_blocks.iter().any(|&b| {
                    self.blocks[b].body.iter().any(|&id| {
                        matches!(self.insts[id as usize].op, Op::Call(f, _) if is_buf_write[f as usize])
                    })
                });
            // VGPR-budget cap for hoisting non-HostTable buffer loads out of
            // loops: count non-HostTable buffer-load dwords already live-in to
            // this loop so repeated `optimise` rounds stay strictly bounded.
            const LICM_LOAD_DWORD_CAP: u32 = 16;
            let mut live_in_load_dwords: u32 = 0;
            if let Some(ff) = fixed.as_ref()
                && !loop_has_buf_write
            {
                let mut seen_live_load: FxHashMap<(u32, u8), ()> = FxHashMap::default();
                for &lb in &loop_blocks {
                    let mut count_val = |v: V| {
                        let V::Inst(src) = v else { return };
                        let db = def_block[src as usize];
                        if db == usize::MAX || in_loop[db] {
                            return;
                        }
                        match &self.insts[src as usize].op {
                            Op::Extract(V::Inst(ld), lane)
                                if *lane < 4
                                    && matches!(self.insts[*ld as usize].op, Op::Call(f, _) if ff.buf_load[f as usize])
                                    && !self.fixed_read(*ld, false, ff) =>
                            {
                                if seen_live_load.insert((*ld, *lane as u8), ()).is_none() {
                                    live_in_load_dwords += 1;
                                }
                            }
                            Op::Call(f, _)
                                if ff.buf_load[*f as usize]
                                    && !self.fixed_read(src, false, ff) =>
                            {
                                let dw = self
                                    .raw_buf_load_info(src, &raw_buf_load_fn)
                                    .map(|(_, m)| m.count_ones())
                                    .unwrap_or(4);
                                if seen_live_load.insert((src, 255), ()).is_none() {
                                    live_in_load_dwords += dw;
                                }
                            }
                            _ => {}
                        }
                    };
                    for &uid in &self.blocks[lb].phis {
                        if let Op::Phi(inc) = &self.insts[uid as usize].op {
                            for &(v, pred) in inc {
                                // Header phi entry values from outside the loop are consumed
                                // once on entry, not held live across loop iterations.
                                if lb != h || in_loop[pred] {
                                    count_val(v);
                                }
                            }
                        }
                    }
                    for &uid in &self.blocks[lb].body {
                        for_each_operand(&self.insts[uid as usize].op, &mut count_val);
                    }
                }
            }
            let check_other = loop_blocks.len() <= 64
                && !has_discard[h]
                && !matches!(self.blocks[h].term, None | Some(Term::Ret))
                && successors(self.blocks[h].term)
                    .iter()
                    .all(|&s| in_loop[s] && s != h && !is_header[s]);

            let mut hoisted: Vec<u32> = Vec::new();
            let mut hoisted_blocks: Vec<usize> = Vec::new();

            for &b in &loop_blocks {
                let guaranteed = if b == h {
                    true
                } else if check_other {
                    state.fill(0);
                    !can_avoid(
                        &self.blocks,
                        h,
                        h,
                        b,
                        &in_loop,
                        &is_header,
                        &has_discard,
                        &mut state,
                    )
                } else {
                    false
                };
                let mut block_had_hoist = false;
                for &id in &self.blocks[b].body {
                    if let Some(df) = discard_fn
                        && matches!(self.insts[id as usize].op, Op::Call(f, _) if f == df)
                    {
                        break;
                    }
                    if !live[id as usize] || !guaranteed {
                        continue;
                    }
                    let class = self.class(effects, id);
                    let mut load_dwords = 0u32;
                    let hoistable = match class {
                        Effect::Pure => match &self.insts[id as usize].op {
                            Op::Call(f, args) if Some(*f) == heap_fn || Some(*f) == bind_fn => {
                                // Only uniform handles (`nonuniform == false`): never hoist
                                // `NonUniformResourceIndex` out of waterfall loops.
                                args.get(3).and_then(|&v| self.int_k(v)) == Some((1, 0))
                            }
                            Op::Call(f, args) if Some(*f) == unary_f32_fn => {
                                // Never hoist pixel derivatives (opcodes 83..=86).
                                !matches!(
                                    args.first().and_then(|&v| self.int_k(v)),
                                    Some((_, 83..=86))
                                )
                            }
                            _ => true,
                        },
                        Effect::Reads => fixed.as_ref().is_some_and(|ff| {
                            if self.fixed_read(id, false, ff) {
                                // Host immutable tables (t252..t255): always hoist, uncapped.
                                return true;
                            }
                            if loop_has_buf_write || !self.fixed_read(id, true, ff) {
                                return false;
                            }
                            // In buffer-writing shaders, restrict store-free-loop load LICM
                            // to read-only SRV handles (never hoist a UAV spin-poll).
                            if any_buf_store {
                                let is_srv = matches!(
                                    &self.insts[id as usize].op,
                                    Op::Call(_, args) if args.len() >= 2 && self.is_readonly_srv_handle(args[1], ff.annotate)
                                );
                                if !is_srv {
                                    return false;
                                }
                            }
                            let dw = self
                                .raw_buf_load_info(id, &raw_buf_load_fn)
                                .map(|(_, m)| m.count_ones())
                                .unwrap_or(4);
                            if live_in_load_dwords + dw <= LICM_LOAD_DWORD_CAP {
                                load_dwords = dw;
                                true
                            } else {
                                false
                            }
                        }),
                        Effect::Lanes | Effect::Writes => false,
                    };
                    if !hoistable {
                        continue;
                    }
                    let mut invariant = true;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            let db = def_block[src as usize];
                            if db == usize::MAX || (in_loop[db] && !hoisted_flag[src as usize]) {
                                invariant = false;
                            }
                        }
                    });
                    if !invariant {
                        continue;
                    }
                    live_in_load_dwords += load_dwords;
                    hoisted_flag[id as usize] = true;
                    hoisted.push(id);
                    block_had_hoist = true;
                }
                if block_had_hoist {
                    hoisted_blocks.push(b);
                }
            }

            if hoisted.is_empty() {
                continue;
            }

            for &b in &hoisted_blocks {
                self.blocks[b].body.retain(|&id| !hoisted_flag[id as usize]);
            }

            match preheader {
                Preheader::Existing(p) => {
                    for &id in &hoisted {
                        def_block[id as usize] = p;
                        hoisted_flag[id as usize] = false;
                    }
                    self.blocks[p].body.extend(hoisted);
                    any_changed = true;
                }
                Preheader::SplitCond(p) => {
                    let ph = self.new_block();
                    self.terminate(ph, Term::Br(h));
                    self.blocks[p].term = match self.blocks[p].term {
                        Some(Term::CondBr(c, a, b)) if a == h && b != h => {
                            Some(Term::CondBr(c, ph, b))
                        }
                        Some(Term::CondBr(c, a, b)) if b == h && a != h => {
                            Some(Term::CondBr(c, a, ph))
                        }
                        other => other,
                    };
                    for &phi in &self.blocks[h].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == p {
                                    *from = ph;
                                }
                            }
                        }
                    }
                    for &id in &hoisted {
                        hoisted_flag[id as usize] = false;
                    }
                    self.blocks[ph].body = hoisted;
                    // CFG changed (new preheader block added): stop this pass so the
                    // next `optimise` iteration refreshes dominators/preds cleanly.
                    return true;
                }
            }
        }

        any_changed
    }

    /// Hoists duplicate host-immutable table loads (`t252` `SLOT_TABLES`,
    /// `t253` `SLOT_SHIFTS`, `t255` `SLOT_STRIDES`), uniform heap/binding
    /// handles (`createHandleFromHeap`, `createHandleFromBinding`), pre-discard
    /// `isHelperLane.i1()` calls, and only the pure address/decode chains
    /// feeding those primary ops (`feeds_primary`) across sibling blocks to
    /// their lowest common dominator (LCA), and hoists loop-invariant primary
    /// ops out of multi-entry loop headers (before any `dx.op.discard`) to
    /// `idom[loop_header]`.
    ///
    /// Downstream user CBV/buffer byte-offset arithmetic (e.g. `add %shift, 64`
    /// derived from `t252`) and user `annotateHandle` wrappers are intentionally
    /// excluded: hoisting them across sibling branches saves zero dynamic work
    /// per lane and can make sibling `rawBufferLoad` calls share identical SSA
    /// operands across nested diamonds (triggering an NVIDIA Blackwell
    /// DXIL->SASS miscompile in exposure metering shader `5e436c09d90ed218`).
    fn hoist_host_tables(&mut self, effects: &[Effect]) -> bool {
        if self.blocks.len() < 2 || self.insts.is_empty() {
            return false;
        }
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let discard_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.discard")
            .map(|i| i as u32);
        let helper_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.isHelperLane.i1")
            .map(|i| i as u32);
        let has_any_buf_load = ff.buf_load.iter().any(|&x| x);
        if !has_any_buf_load && heap_fn.is_none() && helper_fn.is_none() {
            return false;
        }
        let cbuf_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                short.starts_with("cbufferLoadLegacy.")
            })
            .collect();

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let n_blocks = self.blocks.len();
        let mut inst_block = vec![usize::MAX; n_insts];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                inst_block[id as usize] = b;
            }
        }
        let discard_reaches = if helper_fn.is_some() {
            self.discard_reaches_entry(discard_fn)
        } else {
            Vec::new()
        };

        let mut is_host_table_load = vec![false; n_insts];
        let mut is_handle_op = vec![false; n_insts];
        let mut is_pre_discard_helper = vec![false; n_insts];
        let mut any_seed = false;

        for &b in &tree.order {
            let mut seen_discard = false;
            for &id in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[id as usize].op {
                    if Some(*f) == discard_fn {
                        seen_discard = true;
                        continue;
                    }
                    if ff.buf_load[*f as usize]
                        && args.len() >= 2
                        && self.coalesce_handle_kind(args[1], &ff, heap_fn)
                            == Some(CoalesceHandle::HostTable)
                    {
                        is_host_table_load[id as usize] = true;
                        any_seed = true;
                    } else if (Some(*f) == ff.binding || Some(*f) == heap_fn)
                        && args.get(3).and_then(|&v| self.int_k(v)) == Some((1, 0))
                    {
                        is_handle_op[id as usize] = true;
                        any_seed = true;
                    } else if Some(*f) == ff.annotate {
                        is_handle_op[id as usize] = true;
                        any_seed = true;
                    } else if Some(*f) == helper_fn
                        && !discard_reaches[b]
                        && !seen_discard
                        && args.len() == 1
                        && self.int_k(args[0]) == Some((32, 221))
                    {
                        is_pre_discard_helper[id as usize] = true;
                        any_seed = true;
                    }
                }
            }
        }
        if !any_seed {
            return false;
        }

        let is_safe_int_op = |m: &Self, id: u32| -> bool {
            if m.class(effects, id) != Effect::Pure {
                return false;
            }
            let inst = &m.insts[id as usize];
            match &inst.op {
                Op::Bin(
                    Bin::Add
                    | Bin::Sub
                    | Bin::And
                    | Bin::Or
                    | Bin::Xor
                    | Bin::Shl
                    | Bin::LShr
                    | Bin::AShr,
                    _,
                    _,
                ) => matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)),
                Op::Cmp(_, a, _) => matches!(m.types[m.type_of(*a).0 as usize], TypeDef::Int(_)),
                Op::Select(_, _, _) => matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_)),
                Op::Call(f, args) => m.umin_args(*f, args).is_some() || cbuf_fn[*f as usize],
                _ => false,
            }
        };

        // Forward mark decode chains derived from HostTable loads (`Extract`, `in_heap`,
        // `listed`, `packed_shift`, `UMin`) up to depth 4 so unrelated shader ALU stays untouched.
        let mut table_val = is_host_table_load.clone();
        for _ in 0..4 {
            let mut progress = false;
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if table_val[id as usize] {
                        continue;
                    }
                    let mark = match &self.insts[id as usize].op {
                        Op::Extract(V::Inst(a), _) => table_val[*a as usize],
                        op if is_safe_int_op(self, id)
                            && !matches!(op, Op::Call(f, _) if cbuf_fn[*f as usize]) =>
                        {
                            let mut has_tv = false;
                            for_each_operand(op, |v| {
                                if let V::Inst(x) = v
                                    && table_val[x as usize]
                                {
                                    has_tv = true;
                                }
                            });
                            has_tv
                        }
                        _ => false,
                    };
                    if mark {
                        table_val[id as usize] = true;
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }

        // Backward mark pure address/index chains feeding HostTable loads and heap handles.
        let mut feeds = vec![false; n_insts];
        let mut fwork: std::collections::VecDeque<(u32, u8)> = std::collections::VecDeque::new();
        for id in 0..n_insts {
            if is_host_table_load[id] || is_handle_op[id] {
                feeds[id] = true;
                fwork.push_back((id as u32, 0));
            }
        }
        while let Some((u, depth)) = fwork.pop_front() {
            if depth >= 4 {
                continue;
            }
            for_each_operand(&self.insts[u as usize].op, |v| {
                let V::Inst(x) = v else { return };
                if inst_block[x as usize] == usize::MAX || feeds[x as usize] {
                    return;
                }
                let ok = is_safe_int_op(self, x)
                    || matches!(
                        &self.insts[x as usize].op,
                        Op::Extract(V::Inst(a), _)
                            if table_val[*a as usize]
                                || matches!(&self.insts[*a as usize].op, Op::Call(f, _) if cbuf_fn[*f as usize])
                    );
                if ok {
                    feeds[x as usize] = true;
                    fwork.push_back((x, depth + 1));
                }
            });
        }

        let mut feeds_primary = vec![false; n_insts];
        {
            let mut pw: std::collections::VecDeque<(u32, u8)> = std::collections::VecDeque::new();
            for id in 0..n_insts {
                let primary = is_host_table_load[id]
                    || is_pre_discard_helper[id]
                    || (is_handle_op[id]
                        && matches!(
                            self.insts[id].op,
                            Op::Call(f, _) if Some(f) == ff.binding || Some(f) == heap_fn
                        ));
                if primary {
                    feeds_primary[id] = true;
                    pw.push_back((id as u32, 0));
                }
            }
            while let Some((u, depth)) = pw.pop_front() {
                if depth >= 4 {
                    continue;
                }
                for_each_operand(&self.insts[u as usize].op, |v| {
                    let V::Inst(x) = v else { return };
                    if inst_block[x as usize] == usize::MAX || feeds_primary[x as usize] {
                        return;
                    }
                    if feeds[x as usize] || table_val[x as usize] {
                        feeds_primary[x as usize] = true;
                        pw.push_back((x, depth + 1));
                    }
                });
            }
        }

        let eligible = feeds_primary;
        let mut any_changed = false;

        // Phase A: Hoist structurally identical `feeds_primary` instructions
        // across sibling blocks to their lowest common dominator (LCA),
        // iterating so address -> `t252` load -> extract -> `in_heap` -> `UMin`
        // -> uniform `createHandleFromHeap` hoist together while downstream
        // user CBV/buffer offsets and user `annotateHandle` stay in-branch.
        for _round in 0..8 {
            let mut buckets: FxHashMap<u64, Vec<Vec<u32>>> = FxHashMap::default();
            let mut group_order: Vec<(u64, usize)> = Vec::new();
            for &b in &tree.order {
                for &id in &self.blocks[b].body {
                    if !eligible[id as usize] {
                        continue;
                    }
                    let Some(hash) = inst_key_hash(&self.insts, &self.types, id) else {
                        continue;
                    };
                    let entry = buckets.entry(hash).or_default();
                    if let Some(pos) = entry
                        .iter()
                        .position(|g| inst_key_eq(&self.insts, &self.types, g[0], id))
                    {
                        entry[pos].push(id);
                    } else {
                        let idx = entry.len();
                        entry.push(vec![id]);
                        group_order.push((hash, idx));
                    }
                }
            }

            let mut repl: Vec<Option<V>> = vec![None; n_insts];
            let mut to_move = vec![false; n_insts];
            let mut move_list: Vec<(u32, usize)> = Vec::new();
            let mut round_changed = false;

            for (hash, gidx) in group_order {
                let group = &buckets[&hash][gidx];
                if group.len() < 2 {
                    continue;
                }
                let mut lca = inst_block[group[0] as usize];
                for &id in &group[1..] {
                    lca = tree.lca(lca, inst_block[id as usize]);
                }
                if let Some(&existing) = group.iter().find(|&&id| inst_block[id as usize] == lca) {
                    if repl[existing as usize].is_some() || to_move[existing as usize] {
                        continue;
                    }
                    for &other in group {
                        if other != existing && repl[other as usize].is_none() && !to_move[other as usize] {
                            repl[other as usize] = Some(V::Inst(existing));
                            round_changed = true;
                        }
                    }
                    continue;
                }
                let rep = group[0];
                if repl[rep as usize].is_some() || to_move[rep as usize] {
                    continue;
                }
                let mut ops_ok = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op_id) = v {
                        let ob = inst_block[op_id as usize];
                        if ob == usize::MAX
                            || !tree.dominates(ob, lca)
                            || repl[op_id as usize].is_some()
                            || to_move[op_id as usize]
                        {
                            ops_ok = false;
                        }
                    }
                });
                if !ops_ok {
                    continue;
                }
                to_move[rep as usize] = true;
                move_list.push((rep, lca));
                inst_block[rep as usize] = lca;
                for &other in &group[1..] {
                    if repl[other as usize].is_none() && !to_move[other as usize] {
                        repl[other as usize] = Some(V::Inst(rep));
                    }
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !to_move[id as usize] && repl[id as usize].is_none());
            }
            for (rep, lca) in move_list {
                self.blocks[lca].body.push(rep);
            }
            for &b in &tree.order {
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        // Phase B: Hoist loop-invariant `feeds_primary` instructions out of
        // multi-entry loop headers (before any `dx.op.discard`) to
        // `idom[loop_header]`. Single-preheader loops are handled by `licm`
        // (which splits conditional entry edges into dedicated preheaders);
        // restricting Phase B to multi-entry headers avoids hoisting out of
        // conditional blocks inside loops, bypassing `NonUniformResourceIndex`
        // or `discard` barriers, or stealing single-preheader `CondBr` loops
        // from `licm`.
        let mut is_loop_header = vec![false; n_blocks];
        let mut any_loop = false;
        for &u in &tree.order {
            for &h in successors(self.blocks[u].term).iter() {
                if h == 0 || tree.idom[h] == h || !tree.dominates(h, u) {
                    continue;
                }
                if !is_loop_header[h] {
                    is_loop_header[h] = true;
                    any_loop = true;
                }
            }
        }
        if any_loop {
            for &b in &tree.order {
                if !is_loop_header[b] {
                    continue;
                }
                let mut outside_preds = 0usize;
                let mut prev_pred = usize::MAX;
                let mut preds_sorted = tree.preds[b].clone();
                preds_sorted.sort_unstable();
                for p in preds_sorted {
                    if p != prev_pred && !tree.dominates(b, p) {
                        outside_preds += 1;
                        prev_pred = p;
                    }
                }
                if outside_preds <= 1 {
                    continue;
                }
                let target = tree.idom[b];
                if target == usize::MAX || target == b {
                    continue;
                }
                let body = std::mem::take(&mut self.blocks[b].body);
                let mut kept = Vec::with_capacity(body.len());
                let mut seen_discard = false;
                for id in body {
                    if let Some(df) = discard_fn
                        && matches!(self.insts[id as usize].op, Op::Call(f, _) if f == df)
                    {
                        seen_discard = true;
                    }
                    if !seen_discard && eligible[id as usize] {
                        let mut ops_ok = true;
                        for_each_operand(&self.insts[id as usize].op, |v| {
                            if let V::Inst(op_id) = v {
                                let ob = inst_block[op_id as usize];
                                if ob == usize::MAX || !tree.dominates(ob, target) {
                                    ops_ok = false;
                                }
                            }
                        });
                        if ops_ok {
                            self.blocks[target].body.push(id);
                            inst_block[id as usize] = target;
                            any_changed = true;
                            continue;
                        }
                    }
                    kept.push(id);
                }
                self.blocks[b].body = kept;
            }
        }

        any_changed
    }

    /// Classifies handles provably safe from straddling for same-BB scalar
    /// `rawBufferLoad.i32(mask=1)` coalescing.
    fn coalesce_handle_kind(
        &self,
        h: V,
        ff: &FixedFuncs,
        heap_fn: Option<u32>,
    ) -> Option<CoalesceHandle> {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let annotated = call(h, ff.annotate)?;
        let raw_h = *annotated.get(1)?;
        let props0 = || -> Option<u64> {
            let V::Const(props) = *annotated.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match self.consts[*fields.first()? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            }
        };
        if let Some(made) = call(raw_h, ff.binding) {
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
                return None;
            }
            let slot = field(0)?;
            if slot == u64::from(SLOT_TABLES)
                || slot == u64::from(SLOT_SHIFTS)
                || slot == u64::from(SLOT_STRIDES)
            {
                return Some(CoalesceHandle::HostTable);
            }
            if slot == u64::from(SLOT_MEMORY) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
            // Root raw SRV (`t0..t31` etc., not RTAS `props0 == 16`).
            if slot < u64::from(SLOT_TABLES) && props0() == Some(11) {
                return Some(CoalesceHandle::RawSrv);
            }
            return None;
        }
        if let Some(made) = call(raw_h, heap_fn) {
            // Must be view heap (`sampler == false`) and raw SRV (`props0 == 11`, not UAV).
            if self.int_k(*made.get(2)?) != Some((1, 0)) || props0() != Some(11) {
                return None;
            }
            let heap_slot = u64::from(heap_view_slot());
            let mut idx = *made.get(1)?;
            // Unwrap optional `UMin(idx, VIEW_LIMIT)` clamp emitted by `Shader::heap_handle`.
            if let V::Inst(u) = idx
                && let Op::Call(uf, uargs) = &self.insts[u as usize].op
                && let Some((a, b)) = self.umin_args(*uf, uargs)
            {
                if self.int_k(b).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = a;
                } else if self.int_k(a).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = b;
                }
            }
            if self.int_k(idx) == Some((32, heap_slot)) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
            return Some(CoalesceHandle::RawSrv);
        }
        None
    }

    /// Caps raw-buffer alignment to the actual vector access width so narrow
    /// masks never claim wider alignment than their byte size (`mask=1 => 4`,
    /// `mask=3 => min(prov, 8)`, `mask=7 => 4`, `mask=15 => min(prov, 16)`).
    #[inline]
    pub(crate) fn raw_access_align(mask: u8, prov: u32) -> u32 {
        match mask {
            15 => {
                if prov >= 16 {
                    16
                } else if prov >= 8 {
                    8
                } else {
                    4
                }
            }
            3 => {
                if prov >= 8 {
                    8
                } else {
                    4
                }
            }
            _ => 4,
        }
    }

    /// Upgrades `align` on provably 8B/16B-aligned `dx.op.rawBufferLoad.*` and
    /// `dx.op.rawBufferStore.*` (`elementOffset == undef`) capped by actual
    /// access width so host compilers emit single wide `LDG.E.128`/`LDG.E.64`
    /// instead of split 32-bit loads.
    ///
    /// Every host raw buffer view in LARP starts at a 16-byte-aligned base
    /// address (sub-16B remainders are carried in `SLOT_SHIFTS` / `root_bias`,
    /// which are added to `byteOffset` and reduce `known_align` accordingly).
    fn upgrade_raw_load_align(&mut self) -> bool {
        let mut is_raw_load = vec![false; self.funcs.len()];
        let mut is_raw_store = vec![false; self.funcs.len()];
        let mut any_fn = false;
        for (i, f) in self.funcs.iter().enumerate() {
            let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
            if matches!(short, "rawBufferLoad.i32" | "rawBufferLoad.f32") {
                is_raw_load[i] = true;
                any_fn = true;
            } else if matches!(short, "rawBufferStore.i32" | "rawBufferStore.f32") {
                is_raw_store[i] = true;
                any_fn = true;
            }
        }
        if !any_fn {
            return false;
        }
        let reached = self.reached();
        let mut upgrades: Vec<(u32, usize, u32)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let (align_idx, off, mask, cur_align) = if is_raw_load[*f as usize]
                    && args.len() == 6
                    && self.int_k(args[0]) == Some((32, 139))
                    && self.is_undef(args[3])
                {
                    let mask = self.int_k(args[4]).map_or(1, |(_, m)| m as u8);
                    let cur = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                    (5usize, args[2], mask, cur)
                } else if is_raw_store[*f as usize]
                    && args.len() == 10
                    && self.int_k(args[0]) == Some((32, 140))
                    && self.is_undef(args[3])
                {
                    let mask = self.int_k(args[8]).map_or(1, |(_, m)| m as u8);
                    let cur = self.int_k(args[9]).map_or(4, |(_, a)| a as u32);
                    (9usize, args[2], mask, cur)
                } else {
                    continue;
                };
                if cur_align >= 16 {
                    continue;
                }
                let prov = self.known_align(off, 12);
                let new_align = Self::raw_access_align(mask, prov);
                if new_align > cur_align {
                    upgrades.push((id, align_idx, new_align));
                }
            }
        }
        if upgrades.is_empty() {
            return false;
        }
        let a8 = self.i32(8);
        let a16 = self.i32(16);
        for (id, align_idx, new_align) in upgrades {
            let val = if new_align >= 16 { a16 } else { a8 };
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[align_idx] = val;
            }
        }
        true
    }

    /// Decomposes a raw-buffer byte offset into `(base, shift, delta, guard)`:
    /// unwraps an optional outer `UMin(x, guard)` clamp, an optional `shifted`
    /// wrap-check (`select(ult(a + shift, shift), a, a + shift)`), and inner
    /// `Bin::Add` / aligned `Bin::Or` constant offsets. Callers MUST verify
    /// that `base + delta_last + shift` cannot wrap `u32` or cross `guard`
    /// Decomposes a raw-buffer byte offset into `(base, shift, delta, guard, scaled_t252)`:
    /// unwraps an optional outer `UMin(x, guard)` clamp, an optional `shifted`
    /// wrap-check (`select(ult(a + shift, shift), a, a + shift)`), an optional
    /// non-wrapping `((base + 32*m) >> 5) << 2` table-index scale (`scaled_t252 = true`),
    /// and inner `Bin::Add` / aligned `Bin::Or` constant offsets. Callers MUST verify
    /// that `base + delta_last + shift` cannot wrap `u32` or cross `guard`
    /// before coalescing across wrapped offsets.
    /// Number of provably-zero low bits (`0..=32`) of a 32-bit integer value,
    /// without `known_align`'s 16-byte DXIL cap so high-aligned shifted offsets
    /// (e.g. `(x << 9) | 64`) are recognized as disjoint non-wrapping additions.
    fn known_low_zeros(&self, v: V, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            let k32 = k as u32;
            return if k32 == 0 { 32 } else { k32.trailing_zeros() };
        }
        if depth == 0 {
            return 0;
        }
        let V::Inst(idx) = v else {
            return 0;
        };
        let next = depth - 1;
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::Shl, x, y) => match self.int_k(*y) {
                Some((32, s)) if s < 32 => (self.known_low_zeros(*x, next) + s as u32).min(32),
                _ => 0,
            },
            Op::Bin(Bin::And, x, y) => self
                .known_low_zeros(*x, next)
                .max(self.known_low_zeros(*y, next)),
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, x, y) => self
                .known_low_zeros(*x, next)
                .min(self.known_low_zeros(*y, next)),
            Op::Bin(Bin::Mul, x, y) => {
                (self.known_low_zeros(*x, next) + self.known_low_zeros(*y, next)).min(32)
            }
            Op::Select(_, x, y) => self
                .known_low_zeros(*x, next)
                .min(self.known_low_zeros(*y, next)),
            Op::Call(f, args) => {
                if let Some((a, b)) = self.umin_args(*f, args) {
                    self.known_low_zeros(a, next)
                        .min(self.known_low_zeros(b, next))
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    fn decompose_raw_offset(&self, mut v: V) -> (Option<V>, Option<V>, u32, Option<u32>, bool) {
        let mut guard: Option<u32> = None;
        let mut shift: Option<V> = None;
        let mut delta = 0u32;

        // 1. Optional outer `UMin(inner, const_guard)` or `shifted_clamped`:
        //    `Add(UMin(off, Sub(CAP, shift)), shift)` / `Add(UMin(off, CAP - sk), sk)`.
        //    If the clamped inner offset is a plain unbounded base (no `+ delta` / `shifted`
        //    inside and `known_u32_max > g`), keep the clamped value itself as the canonical
        //    base so `hoist_base_chain_umin` outputs (`clamped`, `clamped + 4`, ...) share
        //    `(Some(clamped), None, delta, None, false)` and coalesce cleanly.
        let is_shifted_select = |u: V| -> bool {
            let V::Inst(ui) = u else { return false };
            let Op::Select(c, t, f) = self.insts[ui as usize].op else {
                return false;
            };
            let V::Inst(ci) = c else { return false };
            let Op::Cmp(pred::IULT, sum_v, s_v) = self.insts[ci as usize].op else {
                return false;
            };
            if sum_v != f {
                return false;
            }
            let V::Inst(si) = sum_v else { return false };
            matches!(
                self.insts[si as usize].op,
                Op::Bin(Bin::Add, x, y) if (x == t && y == s_v) || (y == t && x == s_v)
            )
        };
        let disjoint_or_const = |u: V, k32: u32| -> bool {
            let tz = self.known_low_zeros(u, 12);
            tz >= 32 || u64::from(k32) < (1u64 << tz)
        };
        let has_inner_offset = |u: V| -> bool {
            let V::Inst(ui) = u else { return false };
            match self.insts[ui as usize].op {
                Op::Bin(Bin::Add, a, b) => self.int_k(a).is_some() || self.int_k(b).is_some(),
                Op::Bin(Bin::Or, a, b) => {
                    self.int_k(b).is_some_and(|(_, k)| disjoint_or_const(a, k as u32))
                        || self.int_k(a).is_some_and(|(_, k)| disjoint_or_const(b, k as u32))
                }
                Op::Select(..) => is_shifted_select(u),
                _ => false,
            }
        };
        if let V::Inst(idx) = v
            && let Op::Bin(Bin::Add, x, y) = self.insts[idx as usize].op
        {
            let match_clamped_shift = |u_val: V, s_val: V| -> Option<(V, V, u32)> {
                let V::Inst(ui) = u_val else { return None };
                let Op::Call(uf, uargs) = &self.insts[ui as usize].op else {
                    return None;
                };
                let (ua, ub) = self.umin_args(*uf, uargs)?;
                let check_cap = |off_v: V, cap_v: V| -> Option<(V, V, u32)> {
                    if let (Some((32, ck)), Some((32, sk))) = (self.int_k(cap_v), self.int_k(s_val))
                        && let Some(g) = (ck as u32).checked_add(sk as u32)
                    {
                        return Some((off_v, s_val, g));
                    }
                    if let V::Inst(ci) = cap_v
                        && let Op::Bin(Bin::Sub, g_v, s2) = self.insts[ci as usize].op
                        && s2 == s_val
                        && let Some((32, gk)) = self.int_k(g_v)
                    {
                        return Some((off_v, s_val, gk as u32));
                    }
                    None
                };
                check_cap(ua, ub).or_else(|| check_cap(ub, ua))
            };
            if let Some((off_v, s_val, g)) =
                match_clamped_shift(x, y).or_else(|| match_clamped_shift(y, x))
                && has_inner_offset(off_v)
            {
                guard = Some(g);
                shift = Some(s_val);
                v = off_v;
            }
        }
        if guard.is_none()
            && let V::Inst(idx) = v
            && let Op::Call(f, args) = &self.insts[idx as usize].op
            && let Some((a, b)) = self.umin_args(*f, args)
        {
            if let Some((32, g)) = self.int_k(b) {
                let g = g as u32;
                if has_inner_offset(a) || self.known_u32_max(a, 12) <= g {
                    guard = Some(g);
                    v = a;
                }
            } else if let Some((32, g)) = self.int_k(a) {
                let g = g as u32;
                if has_inner_offset(b) || self.known_u32_max(b, 12) <= g {
                    guard = Some(g);
                    v = b;
                }
            }
        }

        // 2. Optional `shifted(off, s)` = `select(ult(off + s, s), off, off + s)`.
        if let V::Inst(idx) = v
            && let Op::Select(c, t, f) = self.insts[idx as usize].op
            && let V::Inst(ci) = c
            && let Op::Cmp(pred::IULT, sum_v, s_v) = self.insts[ci as usize].op
            && sum_v == f
            && let V::Inst(si) = sum_v
            && let Op::Bin(Bin::Add, x, y) = self.insts[si as usize].op
            && ((x == t && y == s_v) || (y == t && x == s_v))
        {
            shift = Some(s_v);
            v = t;
        }

        // 3. Unwrap constant `Add` and provably-disjoint `Or` offsets.
        let peel_const = |mut u: V| -> (Option<V>, u32) {
            let mut d = 0u32;
            for _ in 0..8 {
                if let Some((32, k)) = self.int_k(u) {
                    return (None, d.wrapping_add(k as u32));
                }
                let V::Inst(idx) = u else {
                    return (Some(u), d);
                };
                match self.insts[idx as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        if let Some((32, k)) = self.int_k(b) {
                            d = d.wrapping_add(k as u32);
                            u = a;
                        } else if let Some((32, k)) = self.int_k(a) {
                            d = d.wrapping_add(k as u32);
                            u = b;
                        } else {
                            return (Some(u), d);
                        }
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        if let Some((32, k)) = self.int_k(b) {
                            let k32 = k as u32;
                            if disjoint_or_const(a, k32) {
                                d = d.wrapping_add(k32);
                                u = a;
                                continue;
                            }
                        } else if let Some((32, k)) = self.int_k(a) {
                            let k32 = k as u32;
                            if disjoint_or_const(b, k32) {
                                d = d.wrapping_add(k32);
                                u = b;
                                continue;
                            }
                        }
                        return (Some(u), d);
                    }
                    _ => return (Some(u), d),
                }
            }
            (Some(u), d)
        };

        let (base_v, d0) = peel_const(v);
        delta = delta.wrapping_add(d0);

        // 2b. Optional non-wrapping `((base + 32*m) >> 5) << 2 + 4*n` table-descriptor offset
        // (`t252`): when `32*m` is a multiple of 32 and `max(base) + 32*m <= u32::MAX`,
        // `((base + 32*m) >> 5) << 2 + 4*n == ((base >> 5) << 2) + 4*(m + n)` for every `base`
        // (no carry out of the low 5 bits regardless of `base & 31`). Running after `peel_const`
        // ensures `k_val == 0` (`(base >> 5) << 2`) and `k_val == 32*n` (`((base >> 5) << 2) + 4*n`)
        // share the same `(Some(base), None, delta, guard, true)` key for coalescing.
        if shift.is_none()
            && delta <= 0x6000_0000
            && let Some(V::Inst(shl_i)) = base_v
            && let Op::Bin(Bin::Shl, lshr_v, k2) = self.insts[shl_i as usize].op
            && self.int_k(k2) == Some((32, 2))
            && let V::Inst(lshr_i) = lshr_v
            && let Op::Bin(Bin::LShr, inner, k5) = self.insts[lshr_i as usize].op
            && self.int_k(k5) == Some((32, 5))
        {
            let (ib, idelta) = peel_const(inner);
            if idelta & 31 == 0
                && let Some(total_delta) = delta.checked_add(idelta >> 3)
                && ib.is_none_or(|b| u64::from(self.known_u32_max(b, 12)) + u64::from(idelta) <= u64::from(u32::MAX))
            {
                return (ib, None, total_delta, guard, true);
            }
        }
        // Reassociate `(x + dx) + (y + dy)` -> canonical `(min(x, y), max(x, y), dx + dy)`
        // when no `shifted` select was already unwrapped (e.g. after `IULT` folds `shifted`
        // to plain `Add(Add(base, k), shift)` or with root `direct_shift`).
        if shift.is_none()
            && let Some(V::Inst(idx)) = base_v
            && let Op::Bin(Bin::Add, a, b) = self.insts[idx as usize].op
        {
            let (ba, da) = peel_const(a);
            let (bb, db) = peel_const(b);
            if let (Some(va), Some(vb)) = (ba, bb) {
                let (lo, hi) = if va <= vb { (va, vb) } else { (vb, va) };
                return (Some(lo), Some(hi), delta.wrapping_add(da).wrapping_add(db), guard, false);
            }
        }
        (base_v, shift, delta, guard, false)
    }

    /// Hoists shared `UMin(base, cap) [+ shift]` across sibling raw buffer
    /// accesses in the same basic block sharing `(base, cap, shift)` when every
    /// load's constant offset `delta_k` lies strictly inside `known_align(base)`
    /// (`max_delta <= 48`, `max_delta < align`, and `shift` is absent or
    /// `align`-aligned so `cap % align == 0` and `CAP + max_delta <= 0x7fff_fff0`).
    ///
    /// Replaces per-load `UMin(base + delta_k, cap) + shift` with one hoisted
    /// `clamped_base = UMin(base, cap) + shift` plus `clamped_base + delta_k`,
    /// unlocking NVIDIA `[R_base + imm]` addressing and raw load coalescing.
    fn hoist_base_chain_umin(&mut self) -> bool {
        const CAP: u32 = 0x7fff_ffc0;
        let is_raw_op: Vec<Option<bool>> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                if matches!(short, "rawBufferLoad.i32" | "rawBufferLoad.f32") {
                    Some(false)
                } else if matches!(short, "rawBufferStore.i32" | "rawBufferStore.f32") {
                    Some(true)
                } else {
                    None
                }
            })
            .collect();
        if !is_raw_op.iter().any(Option::is_some) {
            return false;
        }
        let Some(umin_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.binary.i32")
            .map(|i| i as u32)
        else {
            return false;
        };
        let i32t = self.int(32);
        let reached = self.reached();
        let mut any_changed = false;

        let peel_const = |m: &Self, mut u: V| -> (Option<V>, u32) {
            let mut d = 0u32;
            for _ in 0..8 {
                if let Some((32, k)) = m.int_k(u) {
                    return (None, d.wrapping_add(k as u32));
                }
                let V::Inst(idx) = u else {
                    return (Some(u), d);
                };
                match m.insts[idx as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        if let Some((32, k)) = m.int_k(b) {
                            d = d.wrapping_add(k as u32);
                            u = a;
                        } else if let Some((32, k)) = m.int_k(a) {
                            d = d.wrapping_add(k as u32);
                            u = b;
                        } else {
                            return (Some(u), d);
                        }
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        if let Some((32, k)) = m.int_k(b) {
                            let k32 = k as u32;
                            if k32 < m.known_align(a, 12) {
                                d = d.wrapping_add(k32);
                                u = a;
                                continue;
                            }
                        } else if let Some((32, k)) = m.int_k(a) {
                            let k32 = k as u32;
                            if k32 < m.known_align(b, 12) {
                                d = d.wrapping_add(k32);
                                u = b;
                                continue;
                            }
                        }
                        return (Some(u), d);
                    }
                    _ => return (Some(u), d),
                }
            }
            (Some(u), d)
        };

        let parse_clamped = |m: &Self, off: V| -> Option<(V, V, Option<V>, u32)> {
            let mut shift: Option<V> = None;
            let mut inner = off;
            let mut cap_v: Option<V> = None;
            if let V::Inst(idx) = inner
                && let Op::Bin(Bin::Add, x, y) = m.insts[idx as usize].op
            {
                let match_cs = |u_val: V, s_val: V| -> Option<(V, V, V)> {
                    let V::Inst(ui) = u_val else { return None };
                    let Op::Call(uf, uargs) = &m.insts[ui as usize].op else {
                        return None;
                    };
                    let (ua, ub) = m.umin_args(*uf, uargs)?;
                    let check_cap = |ov: V, cv: V| -> Option<(V, V, V)> {
                        if let (Some((32, ck)), Some((32, sk))) = (m.int_k(cv), m.int_k(s_val))
                            && (ck as u32).checked_add(sk as u32) == Some(CAP)
                        {
                            return Some((ov, cv, s_val));
                        }
                        if let V::Inst(ci) = cv
                            && let Op::Bin(Bin::Sub, gv, s2) = m.insts[ci as usize].op
                            && s2 == s_val
                            && m.int_k(gv) == Some((32, u64::from(CAP)))
                        {
                            return Some((ov, cv, s_val));
                        }
                        None
                    };
                    check_cap(ua, ub).or_else(|| check_cap(ub, ua))
                };
                if let Some((ov, cv, sv)) = match_cs(x, y).or_else(|| match_cs(y, x)) {
                    inner = ov;
                    cap_v = Some(cv);
                    shift = Some(sv);
                }
            }
            if cap_v.is_none()
                && let V::Inst(idx) = inner
                && let Op::Call(f, args) = &m.insts[idx as usize].op
                && let Some((ua, ub)) = m.umin_args(*f, args)
            {
                if m.int_k(ub) == Some((32, u64::from(CAP))) {
                    inner = ua;
                    cap_v = Some(ub);
                } else if m.int_k(ua) == Some((32, u64::from(CAP))) {
                    inner = ub;
                    cap_v = Some(ua);
                }
            }
            let cap = cap_v?;
            let (Some(base), delta) = peel_const(m, inner) else {
                return None;
            };
            Some((base, cap, shift, delta))
        };

        let op40 = self.i32(40);
        for b in 0..self.blocks.len() {
            if !reached[b] || self.blocks[b].body.len() < 4 {
                continue;
            }
            let mut groups: FxHashMap<(V, V, Option<V>), Vec<(usize, u32, u32)>> =
                FxHashMap::default();
            let mut order: Vec<(V, V, Option<V>)> = Vec::new();
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let Some(is_store) = is_raw_op[*f as usize] else {
                    continue;
                };
                let want_op = if is_store { 140 } else { 139 };
                if args.len() < 4
                    || self.int_k(args[0]) != Some((32, want_op))
                    || !self.is_undef(args[3])
                {
                    continue;
                }
                if let Some((base, cap, shift, delta)) = parse_clamped(self, args[2]) {
                    let key = (base, cap, shift);
                    if !groups.contains_key(&key) {
                        order.push(key);
                    }
                    groups.entry(key).or_default().push((pos, id, delta));
                }
            }
            let mut insert_before: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
            for key in order {
                let entries = &groups[&key];
                if entries.len() < 2 {
                    continue;
                }
                let (base, _cap, shift) = key;
                let max_delta = entries.iter().map(|&(_, _, d)| d).max().unwrap_or(0);
                if max_delta == 0 || max_delta > 192 {
                    continue;
                }
                // Prove `base + delta` cannot wrap u32 for any `delta <= max_delta`:
                // either `max_delta < known_align(base)` (low alignment bits of `base`
                // are zero, so `base + delta` cannot carry out of the aligned block)
                // or `known_u32_max(base) <= u32::MAX - max_delta`.
                let align = self.known_align(base, 12);
                if max_delta >= align && self.known_u32_max(base, 12) > u32::MAX - max_delta {
                    continue;
                }
                // Round `max_delta` up to `align` (<= 16, and 192 % 16 == 0)
                // so `top = CAP - aligned_delta >= 0x7fff_ff00 > CONSTANTS_REACH` stays
                // aligned to `base`, preserving `known_align` on `UMin(base, hoist_cap)`
                // while guaranteeing every hoisted offset `<= CAP = 0x7fff_ffc0`!
                let aligned_delta = (max_delta + align - 1) & !(align - 1);
                let top = CAP - aligned_delta;
                if let Some(sv) = shift
                    && self.known_u32_max(sv, 12) > top
                {
                    continue;
                }
                let first_id = entries[0].1;
                let hoist_cap = match shift {
                    None => self.i32(top),
                    Some(sv) => {
                        if let Some((32, sk)) = self.int_k(sv) {
                            self.i32(top - sk as u32)
                        } else {
                            let ktop = self.i32(top);
                            let sub_id = self.insts.len() as u32;
                            self.insts.push(Inst {
                                ty: i32t,
                                op: Op::Bin(Bin::Sub, ktop, sv),
                            });
                            insert_before.entry(first_id).or_default().push(sub_id);
                            V::Inst(sub_id)
                        }
                    }
                };
                let umin_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i32t,
                    op: Op::Call(umin_fn, vec![op40, base, hoist_cap]),
                });
                insert_before.entry(first_id).or_default().push(umin_id);
                let clamped_base = if let Some(sv) = shift {
                    let add_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32t,
                        op: Op::Bin(Bin::Add, V::Inst(umin_id), sv),
                    });
                    insert_before.entry(first_id).or_default().push(add_id);
                    V::Inst(add_id)
                } else {
                    V::Inst(umin_id)
                };
                for &(_, inst_id, delta) in entries {
                    let new_off = if delta == 0 {
                        clamped_base
                    } else {
                        let dk = self.i32(delta);
                        let off_id = self.insts.len() as u32;
                        self.insts.push(Inst {
                            ty: i32t,
                            op: Op::Bin(Bin::Add, clamped_base, dk),
                        });
                        insert_before.entry(inst_id).or_default().push(off_id);
                        V::Inst(off_id)
                    };
                    if let Op::Call(_, args) = &mut self.insts[inst_id as usize].op {
                        args[2] = new_off;
                    }
                }
                any_changed = true;
            }
            if !insert_before.is_empty() {
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut next = Vec::with_capacity(old.len() + insert_before.len() * 2);
                for id in old {
                    if let Some(added) = insert_before.get(&id) {
                        next.extend_from_slice(added);
                    }
                    next.push(id);
                }
                self.blocks[b].body = next;
            }
        }
        any_changed
    }

    /// Eliminates `dx.op.waveReadLaneFirst.*(v)` (opcode 118) when `v` is
    /// provably wave-uniform in DXIL IR (computed solely from constants,
    /// `groupId`, uniform CBV/read-only-SRV loads, uniform `waveReadLaneFirst` /
    /// `waveActive*` / `waveAllTrue` / `waveAnyTrue` / `waveGetLaneCount`
    /// results, uniform pure ALU, and PHIs on non-divergent entries).
    ///
    /// Also tracks active-lane uniformity through `select(isHelperLane, own, u)`
    /// (when no `dx.op.discard` intervenes) to eliminate redundant pixel-shader
    /// `select(isHelperLane, own, [bitcast](waveReadLaneFirst([bitcast](own))))`
    /// wrappers to `own` (100% bit-exact on both active and helper lanes).
    fn eliminate_uniform_wave_read_first(&mut self, effects: &[Effect]) -> bool {
        let is_wrlf: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.waveReadLaneFirst."))
            .collect();
        if !is_wrlf.iter().any(|&x| x) || self.blocks.is_empty() {
            return false;
        }
        let helper_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.isHelperLane.i1")
            .map(|i| i as u32);
        let discard_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.discard")
            .map(|i| i as u32);
        let discard_reaches = if helper_fn.is_some() && discard_fn.is_some() {
            self.discard_reaches_entry(discard_fn)
        } else {
            Vec::new()
        };

        let tree = self.dominator_tree();
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let ff = self.fixed_funcs();
        let any_buf_store = self.stores_to_buffers();
        let is_buf_write = if any_buf_store {
            self.buffer_write_funcs(true)
        } else {
            Vec::new()
        };
        let buf_write_reaches = if any_buf_store {
            self.buffer_write_reaches_entry(&is_buf_write)
        } else {
            Vec::new()
        };

        // Compute natural-loop membership for every block so a wave-wide op
        // inside divergent control flow is ONLY considered uniform while staying
        // inside every loop that contains its defining block (never across a
        // loop exit where lanes that exited on different iterations reconverge).
        let mut block_loops: Vec<Vec<u32>> = vec![Vec::new(); n_blocks];
        let mut loop_id = 0u32;
        let mut in_loop = vec![false; n_blocks];
        let mut lstack = Vec::new();
        for &h in &tree.order {
            let mut has_back = false;
            in_loop.fill(false);
            in_loop[h] = true;
            lstack.clear();
            for &u in &tree.preds[h] {
                if tree.dominates(h, u) {
                    has_back = true;
                    if !in_loop[u] {
                        in_loop[u] = true;
                        lstack.push(u);
                    }
                }
            }
            if !has_back {
                continue;
            }
            while let Some(cur) = lstack.pop() {
                for &pr in &tree.preds[cur] {
                    if !in_loop[pr] {
                        in_loop[pr] = true;
                        lstack.push(pr);
                    }
                }
            }
            for (b, &m) in in_loop.iter().enumerate() {
                if m {
                    block_loops[b].push(loop_id);
                }
            }
            loop_id += 1;
        }
        // Mark blocks belonging to any irreducible cycle (multi-block SCC with
        // no single dominator header) so `Scope::Local(def_b)` never propagates
        // out of an irreducible loop where lanes may exit on different passes.
        let mut in_irreducible = vec![false; n_blocks];
        {
            let mut idx_cur = 0u32;
            let mut disc = vec![u32::MAX; n_blocks];
            let mut low = vec![0u32; n_blocks];
            let mut on_stack = vec![false; n_blocks];
            let mut scc_stack: Vec<usize> = Vec::new();
            let mut dfs: Vec<(usize, usize)> = Vec::new();
            let mut scc_nodes: Vec<usize> = Vec::new();
            for &start in &tree.order {
                if disc[start] != u32::MAX {
                    continue;
                }
                disc[start] = idx_cur;
                low[start] = idx_cur;
                idx_cur += 1;
                on_stack[start] = true;
                scc_stack.push(start);
                dfs.push((start, 0));
                while let Some((u, si)) = dfs.last_mut() {
                    let u_val = *u;
                    let succs = successors(self.blocks[u_val].term);
                    if *si < succs.len() {
                        let w = succs[*si];
                        *si += 1;
                        if disc[w] == u32::MAX {
                            disc[w] = idx_cur;
                            low[w] = idx_cur;
                            idx_cur += 1;
                            on_stack[w] = true;
                            scc_stack.push(w);
                            dfs.push((w, 0));
                        } else if on_stack[w] && disc[w] < low[u_val] {
                            low[u_val] = disc[w];
                        }
                    } else {
                        dfs.pop();
                        if let Some(&(parent, _)) = dfs.last()
                            && low[u_val] < low[parent]
                        {
                            low[parent] = low[u_val];
                        }
                        if low[u_val] == disc[u_val] {
                            scc_nodes.clear();
                            while let Some(w) = scc_stack.pop() {
                                on_stack[w] = false;
                                scc_nodes.push(w);
                                if w == u_val {
                                    break;
                                }
                            }
                            if scc_nodes.len() > 1 {
                                let has_dom_header = scc_nodes
                                    .iter()
                                    .any(|&cand| scc_nodes.iter().all(|&m| tree.dominates(cand, m)));
                                if !has_dom_header {
                                    for &m in &scc_nodes {
                                        in_irreducible[m] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let loops_subset = |def_b: usize, use_b: usize| -> bool {
            let dl = &block_loops[def_b];
            if dl.is_empty() {
                return true;
            }
            let ul = &block_loops[use_b];
            dl.iter().all(|l| ul.binary_search(l).is_ok())
        };

        // Map `isHelperLane.i1()` definitions to `(block, pos)` and record
        // first discard position per block for sound `no_discard_between`.
        let mut helper_def: Vec<Option<(usize, usize)>> = if helper_fn.is_some() {
            vec![None; n_insts]
        } else {
            Vec::new()
        };
        let mut first_discard_pos: Vec<usize> = if discard_fn.is_some() {
            vec![usize::MAX; n_blocks]
        } else {
            Vec::new()
        };
        if helper_fn.is_some() || discard_fn.is_some() {
            for &b in &tree.order {
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    if let Op::Call(f, args) = &self.insts[id as usize].op {
                        if Some(*f) == helper_fn
                            && args.len() == 1
                            && self.int_k(args[0]) == Some((32, 221))
                        {
                            helper_def[id as usize] = Some((b, pos));
                        }
                        if Some(*f) == discard_fn && first_discard_pos[b] == usize::MAX {
                            first_discard_pos[b] = pos;
                        }
                    }
                }
            }
        }
        let is_valid_helper_cond = |cond: V, use_b: usize, use_pos: usize| -> bool {
            if helper_fn.is_none() {
                return false;
            }
            let V::Inst(hid) = cond else { return false };
            let Some((hb, hpos)) = helper_def[hid as usize] else {
                return false;
            };
            if discard_fn.is_none() {
                return true;
            }
            if hb == use_b {
                hpos < use_pos
                    && !self.blocks[use_b].body[hpos + 1..use_pos].iter().any(|&did| {
                        matches!(self.insts[did as usize].op, Op::Call(f, _) if Some(f) == discard_fn)
                    })
            } else {
                !discard_reaches[use_b] && first_discard_pos[use_b] >= use_pos
            }
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Scope {
            NonUnif,
            Local(usize),
            Global,
        }
        let scope_holds_at = |s: Scope, use_b: usize| -> bool {
            match s {
                Scope::NonUnif => false,
                Scope::Global => true,
                Scope::Local(def_b) => {
                    tree.dominates(def_b, use_b)
                        && loops_subset(def_b, use_b)
                        && (!in_irreducible[def_b] || def_b == use_b)
                }
            }
        };
        let meet_scope = |a: Scope, b: Scope| -> Scope {
            match (a, b) {
                (Scope::NonUnif, _) | (_, Scope::NonUnif) => Scope::NonUnif,
                (Scope::Global, s) | (s, Scope::Global) => s,
                (Scope::Local(b1), Scope::Local(b2)) => {
                    if b1 == b2 || scope_holds_at(Scope::Local(b1), b2) {
                        Scope::Local(b2)
                    } else if scope_holds_at(Scope::Local(b2), b1) {
                        Scope::Local(b1)
                    } else {
                        Scope::NonUnif
                    }
                }
            }
        };

        let mut all_unif = vec![Scope::NonUnif; n_insts];
        let mut active_unif = vec![Scope::NonUnif; n_insts];
        let mut divergent_blk = vec![false; n_blocks];
        let val_scope = |tbl: &[Scope], v: V| -> Scope {
            match v {
                V::Const(c) => {
                    if matches!(self.consts[c as usize].1, Const::Undef) {
                        Scope::NonUnif
                    } else {
                        Scope::Global
                    }
                }
                V::Inst(id) => tbl[id as usize],
                V::Global(_) | V::Func(_) => Scope::Global,
            }
        };

        for _round in 0..4 {
            divergent_blk.fill(false);
            let mut dq = std::collections::VecDeque::new();
            for &b in &tree.order {
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term
                    && t != f
                    && !scope_holds_at(val_scope(&all_unif, c), b)
                {
                    for s in [t, f] {
                        if !divergent_blk[s] {
                            divergent_blk[s] = true;
                            dq.push_back(s);
                        }
                    }
                }
            }
            while let Some(b) = dq.pop_front() {
                for &s in successors(self.blocks[b].term).iter() {
                    if !divergent_blk[s] {
                        divergent_blk[s] = true;
                        dq.push_back(s);
                    }
                }
            }

            let mut progress = false;
            for &b in &tree.order {
                if !divergent_blk[b] {
                    for &p in &self.blocks[b].phis {
                        if all_unif[p as usize] == Scope::Global {
                            continue;
                        }
                        if let Op::Phi(inc) = &self.insts[p as usize].op
                            && !inc.is_empty()
                            && inc
                                .iter()
                                .all(|&(v, _)| val_scope(&all_unif, v) == Scope::Global)
                        {
                            all_unif[p as usize] = Scope::Global;
                            active_unif[p as usize] = Scope::Global;
                            progress = true;
                        }
                    }
                }
                let mut seen_buf_write = false;
                for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                    if any_buf_store
                        && matches!(self.insts[id as usize].op, Op::Call(f, _) if is_buf_write[f as usize])
                    {
                        seen_buf_write = true;
                    }
                    let eval_op = |tbl: &[Scope], allow_helper_select: bool| -> Scope {
                        let fold_args = |args: &[V]| -> Scope {
                            let mut acc = Scope::Global;
                            for &a in args {
                                acc = meet_scope(acc, val_scope(tbl, a));
                                if acc == Scope::NonUnif {
                                    break;
                                }
                            }
                            acc
                        };
                        match &self.insts[id as usize].op {
                            Op::Bin(_, a, bb) | Op::Cmp(_, a, bb) => {
                                meet_scope(val_scope(tbl, *a), val_scope(tbl, *bb))
                            }
                            Op::Cast(_, x) | Op::Extract(x, _) => val_scope(tbl, *x),
                            Op::Select(c, t, f) => {
                                if allow_helper_select && is_valid_helper_cond(*c, b, pos) {
                                    // On every active (non-helper) lane, `isHelperLane == false`,
                                    // so `select(isHelperLane, own, f)` evaluates to `f`.
                                    val_scope(tbl, *f)
                                } else {
                                    meet_scope(
                                        val_scope(tbl, *c),
                                        meet_scope(val_scope(tbl, *t), val_scope(tbl, *f)),
                                    )
                                }
                            }
                            Op::Gep(_, base, idxs) => {
                                let mut acc = val_scope(tbl, *base);
                                for &idx in idxs {
                                    acc = meet_scope(acc, val_scope(tbl, idx));
                                }
                                acc
                            }
                            Op::Load(p) => {
                                let base = match *p {
                                    V::Inst(g) => match &self.insts[g as usize].op {
                                        Op::Gep(_, base, _) => *base,
                                        _ => *p,
                                    },
                                    _ => *p,
                                };
                                if matches!(base, V::Global(g) if self.globals[g as usize].init.is_some())
                                {
                                    val_scope(tbl, *p)
                                } else {
                                    Scope::NonUnif
                                }
                            }
                            Op::Call(f, args) => {
                                let name = self.funcs[*f as usize].name.as_str();
                                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                                if short == "groupId.i32" || short == "waveGetLaneCount" {
                                    Scope::Global
                                } else if short.starts_with("waveReadLaneFirst.")
                                    || short.starts_with("waveActive")
                                    || short == "waveAllTrue"
                                    || short == "waveAnyTrue"
                                {
                                    // In pixel shaders (`helper_fn.is_some()`), wave ops
                                    // exclude helper lanes and return implementation-defined
                                    // values on helper lanes: never mark them `all_unif`
                                    // (`!allow_helper_select`), only `active_unif`.
                                    if helper_fn.is_some() && !allow_helper_select {
                                        Scope::NonUnif
                                    } else if !divergent_blk[b] {
                                        Scope::Global
                                    } else {
                                        Scope::Local(b)
                                    }
                                } else if short.starts_with("waveReadLaneAt.") {
                                    if helper_fn.is_some() && !allow_helper_select {
                                        Scope::NonUnif
                                    } else {
                                        match args.get(2) {
                                            Some(&lane) => {
                                                let ls = val_scope(tbl, lane);
                                                if ls == Scope::NonUnif {
                                                    Scope::NonUnif
                                                } else if !divergent_blk[b] && ls == Scope::Global {
                                                    Scope::Global
                                                } else {
                                                    meet_scope(ls, Scope::Local(b))
                                                }
                                            }
                                            None => Scope::NonUnif,
                                        }
                                    }
                                } else if short == "createHandleFromHeap"
                                    || short == "createHandleFromBinding"
                                {
                                    if args.get(3).and_then(|&v| self.int_k(v)) == Some((1, 0)) {
                                        fold_args(args)
                                    } else {
                                        Scope::NonUnif
                                    }
                                } else if short == "annotateHandle"
                                    || short.starts_with("cbufferLoadLegacy.")
                                    || short.starts_with("getDimensions")
                                    || short.starts_with("binary.")
                                    || short.starts_with("tertiary.")
                                    || short.starts_with("dot")
                                    || short.starts_with("unaryBits.")
                                    || short == "legacyF16ToF32"
                                    || short == "legacyF32ToF16"
                                    || short == "makeDouble"
                                    || short == "splitDouble"
                                {
                                    fold_args(args)
                                } else if short.starts_with("unary.") {
                                    if !matches!(
                                        args.first().and_then(|&v| self.int_k(v)),
                                        Some((_, 83..=86))
                                    ) {
                                        fold_args(args)
                                    } else {
                                        Scope::NonUnif
                                    }
                                } else if short.starts_with("rawBufferLoad.")
                                    || short.starts_with("bufferLoad.")
                                    || short.starts_with("textureLoad.")
                                {
                                    let is_table = self.fixed_read(id, false, &ff);
                                    let srv_ok = is_table
                                        || ((!any_buf_store
                                            || (!buf_write_reaches[b] && !seen_buf_write))
                                            && args.get(1).is_some_and(|&h| {
                                                self.is_readonly_srv_handle(h, ff.annotate)
                                            }));
                                    if srv_ok {
                                        let mut acc = Scope::Global;
                                        for (idx, &a) in args.iter().enumerate() {
                                            if idx >= 3 && self.is_undef(a) {
                                                continue;
                                            }
                                            acc = meet_scope(acc, val_scope(tbl, a));
                                            if acc == Scope::NonUnif {
                                                break;
                                            }
                                        }
                                        acc
                                    } else {
                                        Scope::NonUnif
                                    }
                                } else {
                                    let _ = effects;
                                    Scope::NonUnif
                                }
                            }
                            _ => Scope::NonUnif,
                        }
                    };
                    let next_all = eval_op(&all_unif, false);
                    if next_all != all_unif[id as usize]
                        && (all_unif[id as usize] == Scope::NonUnif || next_all == Scope::Global)
                    {
                        all_unif[id as usize] = next_all;
                        progress = true;
                    }
                    let next_act = eval_op(&active_unif, true);
                    let next_act = if all_unif[id as usize] == Scope::Global {
                        Scope::Global
                    } else if next_act == Scope::NonUnif {
                        all_unif[id as usize]
                    } else {
                        next_act
                    };
                    if next_act != active_unif[id as usize]
                        && (active_unif[id as usize] == Scope::NonUnif || next_act == Scope::Global)
                    {
                        active_unif[id as usize] = next_act;
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;
        for &b in &tree.order {
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                match &self.insts[id as usize].op {
                    Op::Call(f, args)
                        if is_wrlf[*f as usize]
                            && args.len() == 2
                            && self.int_k(args[0]) == Some((32, 118)) =>
                    {
                        let val = args[1];
                        if scope_holds_at(val_scope(&all_unif, val), b)
                            && self.type_of(val) == self.insts[id as usize].ty
                        {
                            repl[id as usize] = Some(val);
                            changed = true;
                        }
                    }
                    Op::Select(cond, own, first)
                        if is_valid_helper_cond(*cond, b, pos)
                            && scope_holds_at(val_scope(&active_unif, *own), b)
                            && self.type_of(*own) == self.insts[id as usize].ty =>
                    {
                        // Match `select(isHelperLane, own, waveReadLaneFirst(own))` or
                        // `select(isHelperLane, own, bitcast(waveReadLaneFirst(bitcast(own))))`.
                        let wrlf_of_own = |cand: V| -> bool {
                            let V::Inst(cid) = cand else { return false };
                            match &self.insts[cid as usize].op {
                                Op::Call(f, args)
                                    if is_wrlf[*f as usize]
                                        && args.len() == 2
                                        && self.int_k(args[0]) == Some((32, 118)) =>
                                {
                                    args[1] == *own
                                }
                                Op::Cast(Cast::Bitcast, V::Inst(wid)) => {
                                    if let Op::Call(f, args) = &self.insts[*wid as usize].op
                                        && is_wrlf[*f as usize]
                                        && args.len() == 2
                                        && self.int_k(args[0]) == Some((32, 118))
                                        && let V::Inst(sid) = args[1]
                                        && let Op::Cast(Cast::Bitcast, orig) =
                                            self.insts[sid as usize].op
                                    {
                                        orig == *own
                                    } else {
                                        false
                                    }
                                }
                                _ => false,
                            }
                        };
                        if wrlf_of_own(*first) {
                            repl[id as usize] = Some(*own);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            return false;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Merges adjacent one-sided diamonds guarded by the exact same condition:
    /// `if (c) { T1 } ; (pure J1) ; if (c) { T2 }` -> `if (c) { T1; J1_for_T2; T2 }`.
    /// Eliminates consecutive `if (flat < out_v)` mesh vertex-export diamonds
    /// and sinks pure unpack ops (`legacyF16ToF32`, `lshr`) inside the single
    /// guard block.
    fn merge_same_cond_diamonds(&mut self, effects: &[Effect]) -> bool {
        let n = self.blocks.len();
        if n < 5 {
            return false;
        }
        let discard_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.discard")
            .map(|i| i as u32);
        let unary_f_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.unary.f"))
            .collect();
        let load_in_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.loadInput."))
            .collect();

        let mut any_changed = false;
        for _round in 0..16 {
            let reached = self.reached();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                for &s in successors(self.blocks[b].term).iter() {
                    preds[s].push(b);
                }
            }
            for ps in &mut preds {
                ps.sort_unstable();
                ps.dedup();
            }

            let mut round_changed = false;
            let mut skip = vec![false; n];
            for h1 in 0..n {
                if !reached[h1] || skip[h1] {
                    continue;
                }
                let Some(Term::CondBr(c1, a1, b1)) = self.blocks[h1].term else {
                    continue;
                };
                if a1 == b1 {
                    continue;
                }
                let pair = if self.blocks[a1].term.is_some_and(|t| matches!(t, Term::Br(j) if j == b1))
                    && preds[a1] == [h1]
                {
                    Some((a1, b1, true))
                } else if self.blocks[b1].term.is_some_and(|t| matches!(t, Term::Br(j) if j == a1))
                    && preds[b1] == [h1]
                {
                    Some((b1, a1, false))
                } else {
                    None
                };
                let Some((t1, j1, pol)) = pair else {
                    continue;
                };
                if skip[t1] || skip[j1] || j1 == h1 || j1 == t1 {
                    continue;
                }
                if !self.blocks[t1].phis.is_empty() || !self.blocks[j1].phis.is_empty() {
                    continue;
                }
                let mut want_j1_preds = vec![h1, t1];
                want_j1_preds.sort_unstable();
                if preds[j1] != want_j1_preds {
                    continue;
                }
                if let Some(df) = discard_fn
                    && self.blocks[t1]
                        .body
                        .iter()
                        .any(|&id| matches!(self.insts[id as usize].op, Op::Call(f, _) if f == df))
                {
                    continue;
                }
                let Some(Term::CondBr(c2, a2, b2)) = self.blocks[j1].term else {
                    continue;
                };
                if c2 != c1 || a2 == b2 {
                    continue;
                }
                let (t2, j2) = if pol { (a2, b2) } else { (b2, a2) };
                if skip[t2]
                    || skip[j2]
                    || t2 == h1
                    || t2 == t1
                    || t2 == j1
                    || j2 == h1
                    || j2 == t1
                    || j2 == j1
                    || j2 == t2
                {
                    continue;
                }
                if preds[t2] != [j1]
                    || !self.blocks[t2].phis.is_empty()
                    || !self.blocks[j2].phis.is_empty()
                    || !matches!(self.blocks[t2].term, Some(Term::Br(x)) if x == j2)
                {
                    continue;
                }
                let j1_pure = self.blocks[j1].body.iter().all(|&id| {
                    if self.class(effects, id) != Effect::Pure {
                        return false;
                    }
                    if let Op::Call(f, args) = &self.insts[id as usize].op
                        && unary_f_fn[*f as usize]
                        && matches!(args.first().and_then(|&v| self.int_k(v)), Some((_, 83..=86)))
                    {
                        return false;
                    }
                    true
                });
                if !j1_pure {
                    continue;
                }

                let j1_body = &self.blocks[j1].body;
                let mut for_t2 = Vec::new();
                let mut for_h1 = Vec::new();
                if !j1_body.is_empty() {
                    let mut in_j1: FxHashMap<u32, usize> = FxHashMap::default();
                    for (idx, &id) in j1_body.iter().enumerate() {
                        in_j1.insert(id, idx);
                    }
                    let mut used_outside_t2 = vec![false; j1_body.len()];
                    // Never sink `dx.op.loadInput.*` into `for_t2` inside the
                    // divergent `if (c1)` branch; keep it in unconditional `for_h1`
                    // so all 2x2 quad lanes execute attribute interpolation.
                    for (pos, &id) in j1_body.iter().enumerate() {
                        if matches!(
                            self.insts[id as usize].op,
                            Op::Call(f, _) if load_in_fn[f as usize]
                        ) {
                            used_outside_t2[pos] = true;
                        }
                    }
                    for b in 0..n {
                        if !reached[b] || b == t2 || b == j1 {
                            continue;
                        }
                        for &uid in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                            for_each_operand(&self.insts[uid as usize].op, |v| {
                                if let V::Inst(src) = v
                                    && let Some(&pos) = in_j1.get(&src)
                                {
                                    used_outside_t2[pos] = true;
                                }
                            });
                        }
                        if let Some(Term::CondBr(V::Inst(src), ..)) = self.blocks[b].term
                            && let Some(&pos) = in_j1.get(&src)
                        {
                            used_outside_t2[pos] = true;
                        }
                    }
                    for pos in (0..j1_body.len()).rev() {
                        if !used_outside_t2[pos] {
                            continue;
                        }
                        for_each_operand(&self.insts[j1_body[pos] as usize].op, |v| {
                            if let V::Inst(src) = v
                                && let Some(&p2) = in_j1.get(&src)
                            {
                                used_outside_t2[p2] = true;
                            }
                        });
                    }
                    for (pos, &id) in j1_body.iter().enumerate() {
                        if used_outside_t2[pos] {
                            for_h1.push(id);
                        } else {
                            for_t2.push(id);
                        }
                    }
                    if for_h1.len() > 24 {
                        continue;
                    }
                }

                let t2_body = std::mem::take(&mut self.blocks[t2].body);
                self.blocks[j1].body.clear();
                self.blocks[h1].body.extend(for_h1);
                self.blocks[t1].body.extend(for_t2);
                self.blocks[t1].body.extend(t2_body);
                self.blocks[t1].term = Some(Term::Br(j2));
                self.blocks[h1].term = Some(if pol {
                    Term::CondBr(c1, t1, j2)
                } else {
                    Term::CondBr(c1, j2, t1)
                });
                self.blocks[j1].term = None;
                self.blocks[t2].term = None;
                skip[h1] = true;
                skip[t1] = true;
                skip[j1] = true;
                skip[t2] = true;
                skip[j2] = true;
                round_changed = true;
                any_changed = true;
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    /// Guarded same-BB post-clamp coalescing of adjacent `rawBufferLoad.i32`
    /// calls (`mask` in `1, 3, 7`) on provably non-straddling handles into
    /// 2/3/4-dword vector loads (`mask = 3/7/15`) with true alignment.
    fn coalesce_raw_loads(&mut self, effects: &[Effect]) -> bool {
        let Some(raw_load_i32_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.rawBufferLoad.i32")
            .map(|i| i as u32)
        else {
            return false;
        };
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let n_insts = self.insts.len();
        let mut unsafe_coalesce = vec![false; n_insts];
        let mut has_extract = vec![false; n_insts];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        has_extract[*src as usize] = true;
                    }
                    Op::Extract(V::Inst(src), _) => unsafe_coalesce[*src as usize] = true,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            unsafe_coalesce[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                unsafe_coalesce[src as usize] = true;
            }
        }

        const COALESCE_MAX_DIST: usize = 24;
        // Generic contiguous heap/root raw SRVs can safely coalesce interleaved
        // out-of-order loads inside a single write-free BB segment up to 96 insts.
        const RAW_SRV_COALESCE_MAX_DIST: usize = 96;
        // Host-immutable tables (`t252`/`t253`/`t255`) are never modified by shader writes
        // and their adjacent slots are often 15..300 instructions apart across table uses.
        const HOST_TABLE_COALESCE_MAX_DIST: usize = 512;

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            handle: V,
            elem_off: V,
            off: V,
            base: Option<V>,
            shift: Option<V>,
            delta: u32,
            width: u32,
            guard: Option<u32>,
            scaled_t252: bool,
            orig_align: u32,
        }

        let reached = self.reached();
        let mut widened: Vec<(u32, u8, u32)> = Vec::new();
        let mut rewrites: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        let mut any_rewritten = false;
        let mut seg: Vec<Cand> = Vec::new();
        let mut raw_srv_seg: Vec<Cand> = Vec::new();
        let mut host_seg: Vec<Cand> = Vec::new();

        // Out-of-order coalescer shared by `HostTable` (`t252`/`t253`/`t255`, survives
        // shader writes, `HOST_TABLE_COALESCE_MAX_DIST`), `RawSrv` (generic heap/root
        // raw SRVs, flushed on every `Effect::Writes`, `RAW_SRV_COALESCE_MAX_DIST`), and
        // `AlignedGranule16` (16B-aligned same-granule loads, flushed on `Effect::Writes`,
        // `COALESCE_MAX_DIST`). Moves the lowest-offset load (and its pure offset chain
        // if needed) ahead of the earliest matched load to preserve SSA dominance.
        let mut block_moves: Vec<(usize, Vec<(usize, Vec<u32>)>, Vec<u32>)> = Vec::new();
        let flush_ooo_seg = |m: &Self,
                             blk_body: &[u32],
                             ooo_seg: &mut Vec<Cand>,
                             max_dist: usize,
                             allow_two_gap: bool,
                             same_granule16: bool,
                             widened: &mut Vec<(u32, u8, u32)>,
                             rewrites: &mut [Option<(u32, u32)>],
                             any_rewritten: &mut bool,
                             pos_in_blk_slot: &mut Option<FxHashMap<u32, usize>>,
                             moved_set: &mut Vec<u32>,
                             insertions: &mut Vec<(usize, Vec<u32>)>| {
            if ooo_seg.len() < 2 {
                ooo_seg.clear();
                return;
            }
            let pos_in_blk = pos_in_blk_slot.get_or_insert_with(|| {
                let mut map: FxHashMap<u32, usize> = FxHashMap::default();
                for (p, &id) in blk_body.iter().enumerate() {
                    map.insert(id, p);
                }
                map
            });
            let dominates_pos = |v: V, limit_pos: usize| -> bool {
                match v {
                    V::Inst(id) => pos_in_blk.get(&id).is_none_or(|&p| p < limit_pos),
                    _ => true,
                }
            };
            fn collect_pure_offset_prefix(
                m: &Module,
                v: V,
                limit_pos: usize,
                pos_in_blk: &FxHashMap<u32, usize>,
                moved_set: &[u32],
                out: &mut Vec<u32>,
                depth: u32,
            ) -> bool {
                let V::Inst(id) = v else { return true };
                let Some(&p) = pos_in_blk.get(&id) else {
                    return true;
                };
                if p < limit_pos {
                    return true;
                }
                if out.contains(&id) {
                    return true;
                }
                if depth == 0 || out.len() >= 8 || moved_set.contains(&id) {
                    return false;
                }
                let ok_op = match &m.insts[id as usize].op {
                    Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Shl | Bin::LShr, _, _)
                    | Op::Cmp(..)
                    | Op::Select(..) => true,
                    Op::Call(f, args) => m.umin_args(*f, args).is_some(),
                    _ => false,
                };
                if !ok_op {
                    return false;
                }
                let mut ok = true;
                for_each_operand(&m.insts[id as usize].op, |opnd| {
                    if ok
                        && !collect_pure_offset_prefix(
                            m,
                            opnd,
                            limit_pos,
                            pos_in_blk,
                            moved_set,
                            out,
                            depth - 1,
                        )
                    {
                        ok = false;
                    }
                });
                if !ok || out.len() >= 8 {
                    return false;
                }
                out.push(id);
                true
            }

            let mut order: Vec<usize> = (0..ooo_seg.len()).collect();
            order.sort_unstable_by_key(|&idx| (ooo_seg[idx].delta, ooo_seg[idx].pos));
            let mut consumed = vec![false; ooo_seg.len()];

            for &i in &order {
                if consumed[i] {
                    continue;
                }
                let c0 = ooo_seg[i];
                if m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                if same_granule16
                    && (c0.scaled_t252
                        || c0.base.is_some_and(|b| m.known_align(b, 12) < 16)
                        || c0.shift.is_some_and(|s| m.known_align(s, 12) < 16)
                        || (c0.delta % 16) + 4 * c0.width > 16)
                {
                    continue;
                }
                let max_base = c0.base.map_or(0u64, |b| u64::from(m.known_u32_max(b, 12)));
                let max_shift = c0.shift.map_or(0u64, |s| u64::from(m.known_u32_max(s, 12)));

                // Collect candidate partners within `[c0.delta, c0.delta + 12]` on the same base.
                let mut members: Vec<(usize, u32)> = Vec::new(); // (seg_idx, lane_offset)
                let mut earliest_pos = c0.pos;
                let mut latest_pos = c0.pos;
                let mut prefix_scratch: Vec<u32> = Vec::new();
                for &j in &order {
                    if j == i || consumed[j] {
                        continue;
                    }
                    let cj = ooo_seg[j];
                    if cj.handle != c0.handle
                        || cj.elem_off != c0.elem_off
                        || cj.base != c0.base
                        || cj.shift != c0.shift
                        || cj.guard != c0.guard
                        || cj.scaled_t252 != c0.scaled_t252
                    {
                        continue;
                    }
                    if cj.delta < c0.delta {
                        continue;
                    }
                    if same_granule16
                        && ((c0.delta & !15) != (cj.delta & !15)
                            || (cj.delta % 16) + 4 * cj.width > 16)
                    {
                        continue;
                    }
                    let diff = cj.delta - c0.delta;
                    if diff > 12 || diff % 4 != 0 {
                        continue;
                    }
                    let lane = diff / 4;
                    if lane + cj.width > 4 {
                        continue;
                    }
                    if c0.shift.is_some() || c0.guard.is_some() {
                        let end_delta = u64::from(cj.delta) + 4 * u64::from(cj.width - 1);
                        let max_end = max_base + end_delta + max_shift;
                        if max_end > u64::from(u32::MAX) {
                            continue;
                        }
                        if let Some(g) = c0.guard
                            && max_end > u64::from(g)
                        {
                            continue;
                        }
                    }
                    let next_lo = earliest_pos.min(cj.pos);
                    let next_hi = latest_pos.max(cj.pos);
                    if next_hi - next_lo > max_dist {
                        continue;
                    }
                    // If moving `c0` earlier is needed, ensure handle and offset chain can dominate `next_lo`.
                    if c0.pos > next_lo {
                        if !dominates_pos(c0.handle, next_lo) || moved_set.contains(&c0.id) {
                            continue;
                        }
                        prefix_scratch.clear();
                        if !collect_pure_offset_prefix(
                            m,
                            c0.off,
                            next_lo,
                            pos_in_blk,
                            moved_set,
                            &mut prefix_scratch,
                            6,
                        ) {
                            continue;
                        }
                    }
                    earliest_pos = next_lo;
                    latest_pos = next_hi;
                    members.push((j, lane));
                }
                if members.is_empty() {
                    continue;
                }
                let mut total_width = c0.width;
                let mut covered: u8 = (1u8 << c0.width) - 1;
                for &(j, lane) in &members {
                    let w = ooo_seg[j].width;
                    total_width = total_width.max(lane + w);
                    covered |= ((1u8 << w) - 1) << lane;
                }
                // For non-HostTable loads, avoid widening a sparse `{0, 3}` pair
                // across 2 unused intermediate dwords.
                if !allow_two_gap && total_width == 4 && (covered & 0b0110) == 0 {
                    continue;
                }
                // Schedule moving `c0` (and its pure offset chain if after `earliest_pos`)
                // right before `earliest_pos` so SSA dominance holds for all lanes.
                if c0.pos > earliest_pos {
                    if moved_set.contains(&c0.id) {
                        continue;
                    }
                    let mut to_ins = Vec::with_capacity(4);
                    let ok = collect_pure_offset_prefix(
                        m,
                        c0.off,
                        earliest_pos,
                        pos_in_blk,
                        moved_set,
                        &mut to_ins,
                        6,
                    );
                    if !ok {
                        continue;
                    }
                    moved_set.extend_from_slice(&to_ins);
                    to_ins.push(c0.id);
                    moved_set.push(c0.id);
                    insertions.push((earliest_pos, to_ins));
                }
                consumed[i] = true;
                for (j, lane) in members {
                    consumed[j] = true;
                    rewrites[ooo_seg[j].id as usize] = Some((c0.id, lane));
                    *any_rewritten = true;
                }
                let new_mask = (1u8 << total_width) - 1;
                let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                let new_align = Self::raw_access_align(new_mask, prov_align);
                widened.push((c0.id, new_mask, new_align));
            }
            ooo_seg.clear();
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            seg.clear();
            raw_srv_seg.clear();
            host_seg.clear();
            let mut pos_in_blk: Option<FxHashMap<u32, usize>> = None;
            let mut moved_set: Vec<u32> = Vec::new();
            let mut insertions: Vec<(usize, Vec<u32>)> = Vec::new();
            for (pos, &id) in blk.body.iter().enumerate() {
                if self.class(effects, id) == Effect::Writes {
                    // Host tables (`t252`/`t253`/`t255`) are host-immutable, so shader
                    // writes/barriers only flush `AlignedGranule16` (`seg`) and `RawSrv` (`raw_srv_seg`).
                    flush_ooo_seg(
                        self,
                        &blk.body,
                        &mut seg,
                        COALESCE_MAX_DIST,
                        false,
                        true,
                        &mut widened,
                        &mut rewrites,
                        &mut any_rewritten,
                        &mut pos_in_blk,
                        &mut moved_set,
                        &mut insertions,
                    );
                    flush_ooo_seg(
                        self,
                        &blk.body,
                        &mut raw_srv_seg,
                        RAW_SRV_COALESCE_MAX_DIST,
                        false,
                        false,
                        &mut widened,
                        &mut rewrites,
                        &mut any_rewritten,
                        &mut pos_in_blk,
                        &mut moved_set,
                        &mut insertions,
                    );
                    continue;
                }
                if unsafe_coalesce[id as usize] || !has_extract[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *f != raw_load_i32_fn
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                {
                    continue;
                }
                let width = match self.int_k(args[4]) {
                    Some((8, 1)) => 1,
                    Some((8, 3)) => 2,
                    Some((8, 7)) => 3,
                    _ => continue,
                };
                let Some(kind) = self.coalesce_handle_kind(args[1], &ff, heap_fn) else {
                    continue;
                };
                let orig_align = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                let (base, shift, delta, guard, scaled_t252) = self.decompose_raw_offset(args[2]);
                let cand = Cand {
                    id,
                    pos,
                    handle: args[1],
                    elem_off: args[3],
                    off: args[2],
                    base,
                    shift,
                    delta,
                    width,
                    guard,
                    scaled_t252,
                    orig_align,
                };
                match kind {
                    CoalesceHandle::HostTable => host_seg.push(cand),
                    CoalesceHandle::RawSrv => raw_srv_seg.push(cand),
                    CoalesceHandle::AlignedGranule16 => seg.push(cand),
                }
            }
            flush_ooo_seg(
                self,
                &blk.body,
                &mut seg,
                COALESCE_MAX_DIST,
                false,
                true,
                &mut widened,
                &mut rewrites,
                &mut any_rewritten,
                &mut pos_in_blk,
                &mut moved_set,
                &mut insertions,
            );
            flush_ooo_seg(
                self,
                &blk.body,
                &mut raw_srv_seg,
                RAW_SRV_COALESCE_MAX_DIST,
                false,
                false,
                &mut widened,
                &mut rewrites,
                &mut any_rewritten,
                &mut pos_in_blk,
                &mut moved_set,
                &mut insertions,
            );
            flush_ooo_seg(
                self,
                &blk.body,
                &mut host_seg,
                HOST_TABLE_COALESCE_MAX_DIST,
                true,
                false,
                &mut widened,
                &mut rewrites,
                &mut any_rewritten,
                &mut pos_in_blk,
                &mut moved_set,
                &mut insertions,
            );
            if !insertions.is_empty() {
                block_moves.push((b, insertions, moved_set));
            }
        }

        if !any_rewritten {
            return false;
        }
        for (id, new_mask, new_align) in widened {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = m_val;
                args[5] = a_val;
            }
        }
        for (blk_idx, insertions, moved_set) in block_moves {
            let mut ins_map: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
            for (pos, ids) in insertions {
                ins_map.entry(pos).or_default().extend(ids);
            }
            let old = std::mem::take(&mut self.blocks[blk_idx].body);
            let mut next = Vec::with_capacity(old.len());
            for (pos, id) in old.into_iter().enumerate() {
                if let Some(prefix) = ins_map.get(&pos) {
                    next.extend_from_slice(prefix);
                }
                if !moved_set.contains(&id) {
                    next.push(id);
                }
            }
            self.blocks[blk_idx].body = next;
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| rewrites[id as usize].is_none());
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &u in &blk.body {
                if let Op::Extract(V::Inst(src), lane) = insts[u as usize].op
                    && lane < 4
                    && let Some((target, base_lane)) = rewrites[src as usize]
                {
                    insts[u as usize].op = Op::Extract(V::Inst(target), lane + base_lane);
                }
            }
        }
        true
    }

    /// Merges adjacent contiguous `rawBufferStore.i32` (`mask` in `1, 3, 7`)
    /// calls in the same basic block into 2/3/4-dword vector stores (`mask = 3/7/15`)
    /// placed at the latest merged store's position (so all operands dominate
    /// without instruction motion). Flushes strictly on any `Effect::Reads`,
    /// `Effect::Writes` (other than a same-base disjoint candidate store), or
    /// `Effect::Lanes`, and caps `align` with [`Self::raw_access_align`].
    fn coalesce_raw_stores(&mut self, effects: &[Effect]) -> bool {
        let Some(raw_store_i32_fn) = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.rawBufferStore.i32")
            .map(|i| i as u32)
        else {
            return false;
        };

        #[derive(Clone, Copy)]
        struct StoreCand {
            id: u32,
            pos: usize,
            handle: V,
            off: V,
            base: Option<V>,
            shift: Option<V>,
            delta: u32,
            width: u32,
            guard: Option<u32>,
            vals: [V; 4],
            orig_align: u32,
        }

        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut updates: Vec<(u32, V, [V; 4], u8, u32)> = Vec::new();
        let mut delete = vec![false; n_insts];
        let mut seg: Vec<StoreCand> = Vec::new();

        let flush = |m: &Self,
                     seg: &mut Vec<StoreCand>,
                     updates: &mut Vec<(u32, V, [V; 4], u8, u32)>,
                     delete: &mut [bool]| {
            if seg.len() < 2 {
                seg.clear();
                return;
            }
            let mut order: Vec<usize> = (0..seg.len()).collect();
            order.sort_unstable_by_key(|&idx| (seg[idx].delta, seg[idx].pos));
            let mut consumed = vec![false; seg.len()];
            for &i in &order {
                if consumed[i] {
                    continue;
                }
                let c0 = seg[i];
                if m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                let max_base = c0.base.map_or(0u64, |b| u64::from(m.known_u32_max(b, 12)));
                let max_shift = c0.shift.map_or(0u64, |s| u64::from(m.known_u32_max(s, 12)));
                let mut cur_width = c0.width;
                let mut vals = c0.vals;
                let mut latest_idx = i;
                let mut group = vec![i];
                for &j in &order {
                    if j == i || consumed[j] {
                        continue;
                    }
                    let cj = seg[j];
                    if cj.handle != c0.handle
                        || cj.base != c0.base
                        || cj.shift != c0.shift
                        || cj.guard != c0.guard
                    {
                        continue;
                    }
                    let Some(want_delta) = c0.delta.checked_add(4 * cur_width) else {
                        break;
                    };
                    if cj.delta != want_delta || cur_width + cj.width > 4 {
                        continue;
                    }
                    if c0.shift.is_some() || c0.guard.is_some() {
                        let max_end =
                            max_base + u64::from(cj.delta) + 4 * u64::from(cj.width - 1) + max_shift;
                        if max_end > u64::from(u32::MAX) {
                            break;
                        }
                        if let Some(g) = c0.guard
                            && max_end > u64::from(g)
                        {
                            break;
                        }
                    }
                    for k in 0..cj.width as usize {
                        vals[cur_width as usize + k] = cj.vals[k];
                    }
                    cur_width += cj.width;
                    if cj.pos > seg[latest_idx].pos {
                        latest_idx = j;
                    }
                    group.push(j);
                    if cur_width == 4 {
                        break;
                    }
                }
                if group.len() < 2 {
                    continue;
                }
                for &idx in &group {
                    consumed[idx] = true;
                    if idx != latest_idx {
                        delete[seg[idx].id as usize] = true;
                    }
                }
                let new_mask = (1u8 << cur_width) - 1;
                let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                let new_align = Self::raw_access_align(new_mask, prov_align);
                updates.push((seg[latest_idx].id, c0.off, vals, new_mask, new_align));
            }
            seg.clear();
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            seg.clear();
            for (pos, &id) in blk.body.iter().enumerate() {
                let eff = self.class(effects, id);
                if eff == Effect::Pure {
                    continue;
                }
                let cand = if let Op::Call(f, args) = &self.insts[id as usize].op
                    && *f == raw_store_i32_fn
                    && args.len() == 10
                    && self.int_k(args[0]) == Some((32, 140))
                    && self.is_undef(args[3])
                {
                    let width = match self.int_k(args[8]) {
                        Some((8, 1)) => Some(1u32),
                        Some((8, 3)) => Some(2),
                        Some((8, 7)) => Some(3),
                        _ => None,
                    };
                    width.and_then(|w| {
                        let (base, shift, delta, guard, scaled_t252) =
                            self.decompose_raw_offset(args[2]);
                        if scaled_t252 {
                            return None;
                        }
                        let orig_align = self.int_k(args[9]).map_or(4, |(_, a)| a as u32);
                        Some(StoreCand {
                            id,
                            pos,
                            handle: args[1],
                            off: args[2],
                            base,
                            shift,
                            delta,
                            width: w,
                            guard,
                            vals: [args[4], args[5], args[6], args[7]],
                            orig_align,
                        })
                    })
                } else {
                    None
                };
                let Some(c) = cand else {
                    // Strict flush on any non-candidate Reads / Writes / Lanes.
                    flush(self, &mut seg, &mut updates, &mut delete);
                    continue;
                };
                // Flush if this store targets a different (handle, base, shift, guard)
                // (could alias!) or overlaps an already-buffered dword in the segment.
                let compatible = seg.first().is_none_or(|first| {
                    first.handle == c.handle
                        && first.base == c.base
                        && first.shift == c.shift
                        && first.guard == c.guard
                        && !seg.iter().any(|prev| {
                            let p_lo = u64::from(prev.delta);
                            let p_hi = p_lo + 4 * u64::from(prev.width);
                            let c_lo = u64::from(c.delta);
                            let c_hi = c_lo + 4 * u64::from(c.width);
                            p_lo < c_hi && c_lo < p_hi
                        })
                });
                if !compatible {
                    flush(self, &mut seg, &mut updates, &mut delete);
                }
                seg.push(c);
            }
            flush(self, &mut seg, &mut updates, &mut delete);
        }

        if updates.is_empty() {
            return false;
        }
        for (id, new_off, vals, new_mask, new_align) in updates {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[2] = new_off;
                args[4] = vals[0];
                args[5] = vals[1];
                args[6] = vals[2];
                args[7] = vals[3];
                args[8] = m_val;
                args[9] = a_val;
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| !delete[id as usize]);
        }
        true
    }

    /// Narrows dead trailing lanes on `dx.op.rawBufferLoad.*` (`15 -> 7/3/1`,
    /// `7 -> 3/1`, `3 -> 1`) whenever residency (`Extract(_, >=4)`) and upper
    /// lanes are unused, re-capping `align` via [`Self::raw_access_align`].
    fn narrow_dead_raw_loads(&mut self) -> bool {
        let is_raw_load: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                matches!(short, "rawBufferLoad.i32" | "rawBufferLoad.f32")
            })
            .collect();
        if !is_raw_load.iter().any(|&x| x) {
            return false;
        }
        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut used_lanes = vec![0u8; n_insts];
        let mut unsafe_narrow = vec![false; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), lane) if *lane < 4 => {
                        used_lanes[*src as usize] |= 1u8 << *lane;
                    }
                    Op::Extract(V::Inst(src), _) => {
                        unsafe_narrow[*src as usize] = true;
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            unsafe_narrow[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                unsafe_narrow[src as usize] = true;
            }
        }

        let mut updates: Vec<(u32, u8, u32)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if unsafe_narrow[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if !is_raw_load[*f as usize]
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                {
                    continue;
                }
                let Some((8, cur_mask_u64)) = self.int_k(args[4]) else {
                    continue;
                };
                let cur_mask = cur_mask_u64 as u8;
                if !matches!(cur_mask, 3 | 7 | 15) {
                    continue;
                }
                let used = used_lanes[id as usize] & cur_mask;
                if used == 0 {
                    continue;
                }
                let want_mask = if used & 0b1000 != 0 {
                    15
                } else if used & 0b0100 != 0 {
                    7
                } else if used & 0b0010 != 0 {
                    3
                } else {
                    1
                };
                if want_mask < cur_mask {
                    let orig_align = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                    let prov_align = self.known_align(args[2], 12).max(orig_align);
                    let new_align = Self::raw_access_align(want_mask, prov_align);
                    updates.push((id, want_mask, new_align));
                }
            }
        }
        if updates.is_empty() {
            return false;
        }
        for (id, new_mask, new_align) in updates {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = m_val;
                args[5] = a_val;
            }
        }
        true
    }

    /// Simplifies `legacy_mul` selects (`select(z, +0.0, fmul(a, b))`) whose
    /// downstream users can never observe the sign of zero (`-0.0` vs `+0.0`).
    ///
    /// When `0 * Inf` and `0 * NaN` are provably impossible (`(fin_a && fin_b)`
    /// or `nz_a || nz_b`), `fmul(a, b)` differs from `legacy_mul(a, b)` ONLY
    /// in the sign bit of zero (`-0.0` vs `+0.0`). When only one factor is
    /// provably finite (`fin_a`), dropping the partner's zero compare likewise
    /// differs ONLY in `-0.0` vs `+0.0`. A backward O(N + E) sensitivity walk
    /// proves which float values have zero-sign-insensitive users so both
    /// rewrites are 100% bit-exact at every shader output/side-effect.
    fn simplify_legacy_mul(&mut self) -> bool {
        let n = self.insts.len();
        if self.blocks.is_empty() || n == 0 {
            return false;
        }
        let reached = self.reached();

        let eq_zero_operand = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if m.float_k(y).is_some_and(|k| k == 0.0) {
                Some(x)
            } else if m.float_k(x).is_some_and(|k| k == 0.0) {
                Some(y)
            } else {
                None
            }
        };

        #[derive(Clone, Copy)]
        struct LmInfo {
            prod: u32,
            ma: V,
            mb: V,
            c_ma: Option<V>,
            c_mb: Option<V>,
        }

        let mut lm_info: Vec<Option<LmInfo>> = vec![None; n];
        let mut lm_ids: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let inst = &self.insts[id as usize];
                if self.types[inst.ty.0 as usize] != TypeDef::Float {
                    continue;
                }
                let Op::Select(c, t, f) = inst.op else {
                    continue;
                };
                if !self.float_k(t).is_some_and(|k| k == 0.0 && k.is_sign_positive()) {
                    continue;
                }
                let V::Inst(prod) = f else { continue };
                let Op::Bin(Bin::Mul, ma, mb) = self.insts[prod as usize].op else {
                    continue;
                };
                if self.types[self.insts[prod as usize].ty.0 as usize] != TypeDef::Float {
                    continue;
                }
                let info = if let Some(z_arg) = eq_zero_operand(self, c)
                    && (z_arg == ma || z_arg == mb)
                {
                    let c_ma = (z_arg == ma).then_some(c);
                    let c_mb = (z_arg == mb).then_some(c);
                    Some(LmInfo { prod, ma, mb, c_ma, c_mb })
                } else if let V::Inst(oi) = c
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(z1), Some(z2)) =
                        (eq_zero_operand(self, c1), eq_zero_operand(self, c2))
                    && ((z1 == ma && z2 == mb) || (z1 == mb && z2 == ma))
                {
                    let (c_ma, c_mb) = if z1 == ma { (c1, c2) } else { (c2, c1) };
                    Some(LmInfo { prod, ma, mb, c_ma: Some(c_ma), c_mb: Some(c_mb) })
                } else {
                    None
                };
                if let Some(info) = info {
                    lm_info[id as usize] = Some(info);
                    lm_ids.push(id);
                }
            }
        }
        if lm_ids.is_empty() {
            return false;
        }

        // Track whether each float `fmul(ma, mb)` is consumed ONLY by `legacy_mul`
        // selects that check `ma == 0.0` (resp. `mb == 0.0`), in which case the
        // enclosing `legacy_mul` absorbs the zero-sign of `ma` (resp. `mb`).
        let mut fmul_used = vec![false; n];
        let mut fmul_checks_a = vec![true; n];
        let mut fmul_checks_b = vec![true; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                let u_lm = lm_info[u as usize];
                for_each_operand(&self.insts[u as usize].op, |opnd| {
                    let V::Inst(x) = opnd else { return };
                    if self.types[self.insts[x as usize].ty.0 as usize] == TypeDef::Float
                        && matches!(self.insts[x as usize].op, Op::Bin(Bin::Mul, _, _))
                    {
                        fmul_used[x as usize] = true;
                        if let Some(info) = u_lm
                            && info.prod == x
                        {
                            if info.c_ma.is_none() {
                                fmul_checks_a[x as usize] = false;
                            }
                            if info.c_mb.is_none() {
                                fmul_checks_b[x as usize] = false;
                            }
                        } else {
                            fmul_checks_a[x as usize] = false;
                            fmul_checks_b[x as usize] = false;
                        }
                    }
                });
            }
        }

        let is_lane_move = |name: &str| {
            name.starts_with("dx.op.waveReadLaneAt.")
                || name.starts_with("dx.op.waveReadLaneFirst.")
                || name.starts_with("dx.op.quadReadLaneAt.")
                || name.starts_with("dx.op.quadOp.")
        };
        let is_float_sink_absorber = |name: &str| {
            name.starts_with("dx.op.sample")
                || name.starts_with("dx.op.calculateLOD")
                || name.starts_with("dx.op.textureGather")
        };

        // Classify how instruction `u` treats the zero-sign of float (or bit-preserving i32
        // carrier) operand `v`.
        let operand_role = |u: u32, v: V| -> u8 {
            // 0 = absorbs zero-sign, 1 = propagates zero-sign to u's result, 2 = directly sensitive
            let V::Inst(vid) = v else { return 2 };
            let v_ty = &self.types[self.insts[vid as usize].ty.0 as usize];
            let inst = &self.insts[u as usize];
            let u_ty = &self.types[inst.ty.0 as usize];
            if *v_ty == TypeDef::Int(32) {
                return match &inst.op {
                    Op::Cast(Cast::Bitcast, _) if *u_ty == TypeDef::Float => 1,
                    Op::Select(_, t, f) if *u_ty == TypeDef::Int(32) && (*t == v || *f == v) => 1,
                    Op::Phi(_) if *u_ty == TypeDef::Int(32) => 1,
                    Op::Call(f, args)
                        if *u_ty == TypeDef::Int(32)
                            && is_lane_move(self.funcs[*f as usize].name.as_str())
                            && args.get(1) == Some(&v)
                            && !args[2..].contains(&v) =>
                    {
                        1
                    }
                    Op::Bin(Bin::And, x, y) if *u_ty == TypeDef::Int(32) => {
                        let other = if *x == v { *y } else { *x };
                        if self.int_value(other) == Some(0x7FFF_FFFF) { 0 } else { 2 }
                    }
                    Op::Bin(Bin::Or, x, y) if *u_ty == TypeDef::Int(32) => {
                        let other = if *x == v { *y } else { *x };
                        if self.int_value(other) == Some(0x8000_0000) { 0 } else { 2 }
                    }
                    Op::Bin(Bin::Xor, x, y) if *u_ty == TypeDef::Int(32) => {
                        let other = if *x == v { *y } else { *x };
                        if self.int_value(other) == Some(0x8000_0000) { 1 } else { 2 }
                    }
                    _ => 2,
                };
            }
            let is_f32 = *u_ty == TypeDef::Float;
            match &inst.op {
                Op::Cmp(p, _, _) if *p <= 15 => 0,
                Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => 0,
                Op::Cast(Cast::Bitcast, _) if *u_ty == TypeDef::Int(32) => 1,
                Op::Bin(Bin::Add, x, y) if is_f32 => {
                    if *x != *y {
                        let other = if *x == v { *y } else { *x };
                        if self.is_provably_not_neg_zero_f32(other, 6) {
                            return 0;
                        }
                    }
                    1
                }
                Op::Bin(Bin::Sub, x, y) if is_f32 => {
                    if *x == v && *y != v {
                        let ok = self.float_k(*y).is_some_and(|k| {
                            !k.is_nan()
                                && ((k == 0.0 && k.is_sign_negative())
                                    || k.is_normal()
                                    || k.is_infinite())
                        }) || self.is_provably_nonzero_finite_f32(*y);
                        if ok {
                            return 0;
                        }
                    } else if *y == v && *x != v && self.is_provably_not_neg_zero_f32(*x, 6) {
                        return 0;
                    }
                    1
                }
                Op::Bin(Bin::Mul, ma, mb) if is_f32 => {
                    if *ma == *mb {
                        // `(-0.0) * (-0.0) == (+0.0) * (+0.0) == +0.0`.
                        0
                    } else if fmul_used[u as usize]
                        && ((*ma == v && fmul_checks_a[u as usize])
                            || (*mb == v && fmul_checks_b[u as usize]))
                    {
                        0
                    } else {
                        1
                    }
                }
                Op::Bin(Bin::SDiv, num, den) if is_f32 => {
                    if *num == v && *den != v { 1 } else { 2 }
                }
                Op::Select(_, _, _) | Op::Phi(_) if is_f32 => 1,
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    if is_float_sink_absorber(name) {
                        0
                    } else if is_lane_move(name)
                        && args.get(1) == Some(&v)
                        && !args[2..].contains(&v)
                    {
                        1
                    } else if name == "dx.op.unary.f32" && args.len() == 2 {
                        match self.int_value(args[0]) {
                            Some(6 | 7 | 12 | 21 | 23) => 0,
                            Some(13 | 22 | 24 | 26 | 27 | 28 | 29) => 1,
                            _ => 2,
                        }
                    } else if name == "dx.op.binary.f32" && args.len() == 3 {
                        match self.int_value(args[0]) {
                            Some(35) => {
                                if args[1] != args[2] {
                                    let other = if args[1] == v { args[2] } else { args[1] };
                                    let mut vis = Vec::new();
                                    if self
                                        .min_val_f32(other, 6, &mut vis)
                                        .is_some_and(|lo| lo >= 1e-30)
                                    {
                                        return 0;
                                    }
                                }
                                1
                            }
                            Some(36) => {
                                if args[1] != args[2] {
                                    let other = if args[1] == v { args[2] } else { args[1] };
                                    let mut vis = Vec::new();
                                    if self
                                        .max_val_f32(other, 6, &mut vis)
                                        .is_some_and(|hi| hi <= -1e-30)
                                    {
                                        return 0;
                                    }
                                }
                                1
                            }
                            _ => 2,
                        }
                    } else if name == "dx.op.tertiary.f32"
                        && args.len() == 4
                        && self.int_value(args[0]) == Some(46)
                    {
                        // Do NOT treat `c == +0.0` as an absorber for `a`/`b`: NVIDIA driver
                        // folds `FMad(a, b, +0.0)` into `FMul(a, b)` preserving `-0.0`.
                        // However, when `a == b` (`x*x + c`), `x*x` is never `-0.0`, so `FMad`
                        // absorbs `-0.0` on ALL operands (`a`, `b`, AND `c`: `(+0.0) + (-0.0) = +0.0`).
                        if args[1] == args[2] {
                            0
                        } else if args[3] == v
                            && self.is_provably_nonneg_f32(args[1], 6)
                            && self.is_provably_nonneg_f32(args[2], 6)
                        {
                            0
                        } else if args[3] != v
                            && (self.is_provably_nonzero_finite_f32(args[3])
                                || {
                                    let mut vis = Vec::new();
                                    self.min_val_f32(args[3], 6, &mut vis)
                                        .is_some_and(|lo| lo >= 1e-30)
                                }
                                || {
                                    let mut vis = Vec::new();
                                    self.max_val_f32(args[3], 6, &mut vis)
                                        .is_some_and(|hi| hi <= -1e-30)
                                })
                        {
                            0
                        } else {
                            1
                        }
                    } else if (name == "dx.op.dot2.f32"
                        && args.len() == 5
                        && self.int_value(args[0]) == Some(54))
                        || (name == "dx.op.dot3.f32"
                            && args.len() == 7
                            && self.int_value(args[0]) == Some(55))
                        || (name == "dx.op.dot4.f32"
                            && args.len() == 9
                            && self.int_value(args[0]) == Some(56))
                    {
                        1
                    } else {
                        2
                    }
                }
                _ => 2,
            }
        };

        // Backward BFS from every directly sensitive float or i32 carrier operand.
        let is_tracked = |v: u32| {
            matches!(
                self.types[self.insts[v as usize].ty.0 as usize],
                TypeDef::Float | TypeDef::Int(32)
            )
        };
        let mut sensitive = vec![false; n];
        let mut work = std::collections::VecDeque::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[u as usize].op, |opnd| {
                    let V::Inst(v) = opnd else { return };
                    if !is_tracked(v) {
                        return;
                    }
                    if !sensitive[v as usize] && operand_role(u, opnd) == 2 {
                        sensitive[v as usize] = true;
                        work.push_back(v);
                    }
                });
            }
        }
        while let Some(u) = work.pop_front() {
            for_each_operand(&self.insts[u as usize].op, |opnd| {
                let V::Inst(v) = opnd else { return };
                if !is_tracked(v) {
                    return;
                }
                if !sensitive[v as usize] && operand_role(u, opnd) != 0 {
                    sensitive[v as usize] = true;
                    work.push_back(v);
                }
            });
        }

        // Strictly mathematically sound `legacy_mul` simplification:
        // Never assume arbitrary resource loads (`textureLoad`, `sample*`, `rawBufferLoad`,
        // `bufferLoad`, `cbufferLoadLegacy`, `loadInput`, `legacyF16ToF32`, `fpext`),
        // unbounded FP32 arithmetic, `Rsqrt(-0.0)`, FTZ-vulnerable normalization, or
        // overflowing `SDiv` are finite. Only simplify using interval-proven finiteness
        // (`is_provably_finite_f32` / `is_provably_nonzero_finite_f32`) and Layer-1
        // `Rsqrt(provably_finite) != 0.0` / `FDiv(normal_const, bounded_finite) != 0.0`
        // (guaranteed strictly normal even under FTZ).
        let is_never_zero = |m: &Self, v: V| -> bool {
            let V::Inst(id) = v else { return false };
            match &m.insts[id as usize].op {
                Op::Call(f, args) => {
                    m.funcs[*f as usize].name == "dx.op.unary.f32"
                        && args.len() == 2
                        && m.int_value(args[0]) == Some(25)
                        && m.is_provably_finite_f32(args[1], 8)
                }
                Op::Bin(Bin::SDiv, num, den)
                    if m.types[m.insts[id as usize].ty.0 as usize] == TypeDef::Float =>
                {
                    let Some(k) = m.float_k(*num).filter(|k| k.is_normal()) else {
                        return false;
                    };
                    let mut vis = Vec::new();
                    let Some(max_den) = m.max_abs_f32(*den, 8, &mut vis) else {
                        return false;
                    };
                    // `|num| / max_den >= 1e-35` is >850x above `f32::MIN_POSITIVE`
                    // (~1.175e-38), so the quotient is strictly normal (or ±Inf when
                    // `den == 0`) and can never flush to `±0.0` under FTZ.
                    max_den == 0.0 || (f64::from(k).abs() / max_den) >= 1e-35
                }
                _ => false,
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any_repl = false;
        let mut changed = false;
        for &id in &lm_ids {
            let info = lm_info[id as usize].expect("lm_info");
            let never_zero_a = is_never_zero(self, info.ma);
            let never_zero_b = is_never_zero(self, info.mb);
            if sensitive[id as usize] {
                // Zero-sign-sensitive: only drop dead `== 0.0` checks on `Rsqrt(provably_finite)`
                // (never equals `0.0` for any finite input, 100% bit-exact for all 2^32 patterns).
                match (info.c_ma, info.c_mb) {
                    (Some(_), None) if never_zero_a => {
                        repl[id as usize] = Some(V::Inst(info.prod));
                        any_repl = true;
                        changed = true;
                    }
                    (None, Some(_)) if never_zero_b => {
                        repl[id as usize] = Some(V::Inst(info.prod));
                        any_repl = true;
                        changed = true;
                    }
                    (Some(_), Some(c_mb)) if never_zero_a && !never_zero_b => {
                        let Op::Select(ref mut cond, _, _) = self.insts[id as usize].op else {
                            unreachable!()
                        };
                        *cond = c_mb;
                        changed = true;
                    }
                    (Some(c_ma), Some(_)) if never_zero_b && !never_zero_a => {
                        let Op::Select(ref mut cond, _, _) = self.insts[id as usize].op else {
                            unreachable!()
                        };
                        *cond = c_ma;
                        changed = true;
                    }
                    (Some(_), Some(_)) if never_zero_a && never_zero_b => {
                        repl[id as usize] = Some(V::Inst(info.prod));
                        any_repl = true;
                        changed = true;
                    }
                    _ => {}
                }
                continue;
            }
            let nz_a = self.is_provably_nonzero_finite_f32(info.ma);
            let nz_b = self.is_provably_nonzero_finite_f32(info.mb);
            let fin_a = nz_a || self.is_provably_finite_f32(info.ma, 8);
            let fin_b = nz_b || self.is_provably_finite_f32(info.mb, 8);

            if (fin_a && fin_b)
                || nz_a
                || nz_b
                || (never_zero_a && never_zero_b)
                || (never_zero_a && info.c_mb.is_none())
                || (never_zero_b && info.c_ma.is_none())
            {
                repl[id as usize] = Some(V::Inst(info.prod));
                any_repl = true;
                changed = true;
            } else if let (Some(c_ma), Some(c_mb)) = (info.c_ma, info.c_mb) {
                // Half-finite or half-never-zero 2-cmp -> 1-cmp:
                // `fin_a` or `never_zero_b` eliminates `c_mb` (keeping `c_ma`);
                // `fin_b` or `never_zero_a` eliminates `c_ma` (keeping `c_mb`).
                if fin_a || never_zero_b {
                    let Op::Select(ref mut cond, _, _) = self.insts[id as usize].op else {
                        unreachable!()
                    };
                    *cond = c_ma;
                    changed = true;
                } else if fin_b || never_zero_a {
                    let Op::Select(ref mut cond, _, _) = self.insts[id as usize].op else {
                        unreachable!()
                    };
                    *cond = c_mb;
                    changed = true;
                }
            }
        }

        if any_repl {
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &u in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[u as usize].op, |v| resolve(&repl, v));
                }
            }
            for (b, blk) in self.blocks.iter_mut().enumerate() {
                if !reached[b] {
                    continue;
                }
                blk.body.retain(|&id| repl[id as usize].is_none());
            }
        }
        changed
    }

    /// Rewrites `i1` select patterns into factored `and`/`or` forms unlocking
    /// `FACTS` `learn(And/Or)` and CSE:
    /// - Pattern 1: `select(c, a, and(a, b))` -> `and(a, or(c, b))` (in-place, 0 allocs)
    /// - Pattern 2: `select(c, or(a, b), a)` -> `or(a, and(c, b))` (in-place, 0 allocs)
    /// - Pattern 3: `select(c, and(a, b), a)` -> `and(a, or(!c, b))`
    /// - Pattern 4: `select(c, a, or(a, b))` -> `or(a, and(!c, b))`
    /// - Pattern 5: `select(c, op(k, x), op(k, y))` -> `op(k, select(c, x, y))`
    ///   for `op` in `{And, Or}` across all 4 operand orderings when at least
    ///   one arm is single-use (instruction count strictly non-increasing).
    /// - Nested select collapse: `select(c2, select(c1, a, b), b)` -> `select(and(c2, c1), a, b)`
    ///   and `select(c2, a, select(c1, a, b))` -> `select(or(c2, c1), a, b)` (in-place, 0 allocs).
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            // Existing `!x` values in `b`, plus cached newly-created `!c` values
            // placed at the earliest valid dominating point in `b`.
            let mut not_cache: FxHashMap<V, (V, usize)> = FxHashMap::default();
            for (k, &id) in self.blocks[b].body.iter().enumerate() {
                if let Op::Bin(Bin::Xor, x, y) = self.insts[id as usize].op {
                    if self.int_k(y) == Some((1, 1)) && !self.is_undef(x) {
                        not_cache.entry(x).or_insert((V::Inst(id), k + 1));
                    } else if self.int_k(x) == Some((1, 1)) && !self.is_undef(y) {
                        not_cache.entry(y).or_insert((V::Inst(id), k + 1));
                    }
                }
            }
            let mut insert_head: Vec<u32> = Vec::new();
            let mut insert_after: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
            let mut insert_before: FxHashMap<usize, Vec<u32>> = FxHashMap::default();

            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let val_doms_u = |v: V, u: u32| -> bool {
                    match v {
                        V::Inst(vid) => {
                            let vb = def_block[vid as usize];
                            if vb == usize::MAX {
                                false
                            } else if vb == b {
                                def_pos[vid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && val_doms_u(c, u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && val_doms_u(c, u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Nested single-use `i1` select collapse (in-place, 2 -> 2, unlocks CSE
                // of shared predicate conjunctions/disjunctions across channels):
                // - `select(c2, select(c1, a, b), b)` -> `select(and(c2, c1), a, b)`
                // - `select(c2, a, select(c1, a, b))` -> `select(or(c2, c1), a, b)`
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && val_doms_u(c, u)
                    && let Op::Select(c1, a1, b1) = self.insts[u as usize].op
                    && b1 == f
                    && !self.is_undef(c1)
                    && !self.is_undef(a1)
                {
                    self.insts[u as usize].op = Op::Bin(Bin::And, c, c1);
                    self.insts[id as usize].op = Op::Select(V::Inst(u), a1, f);
                    mutated[u as usize] = true;
                    mutated[id as usize] = true;
                    changed = true;
                    continue;
                }
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && val_doms_u(c, u)
                    && let Op::Select(c1, a1, b1) = self.insts[u as usize].op
                    && a1 == t
                    && !self.is_undef(c1)
                    && !self.is_undef(b1)
                {
                    self.insts[u as usize].op = Op::Bin(Bin::Or, c, c1);
                    self.insts[id as usize].op = Op::Select(V::Inst(u), t, b1);
                    mutated[u as usize] = true;
                    mutated[id as usize] = true;
                    changed = true;
                    continue;
                }

                // Helper to obtain `!c` dominating `u` (reusing existing `xor(x, true)`
                // if `c` is already negated or cached in `b`, else materializing one
                // `xor(c, true)` right after `c` / at the top of `b`).
                let get_not_c = |m: &mut Self,
                                 not_cache: &mut FxHashMap<V, (V, usize)>,
                                 insert_head: &mut Vec<u32>,
                                 insert_after: &mut FxHashMap<usize, Vec<u32>>,
                                 u: u32|
                 -> Option<V> {
                    if let V::Inst(cid) = c
                        && let Op::Bin(Bin::Xor, x, y) = m.insts[cid as usize].op
                    {
                        let inner = if m.int_k(y) == Some((1, 1)) {
                            Some(x)
                        } else if m.int_k(x) == Some((1, 1)) {
                            Some(y)
                        } else {
                            None
                        };
                        if let Some(orig) = inner
                            && !m.is_undef(orig)
                            && val_doms_u(orig, u)
                        {
                            return Some(orig);
                        }
                    }
                    if let Some(&(nv, npos)) = not_cache.get(&c)
                        && npos < def_pos[u as usize]
                    {
                        return Some(nv);
                    }
                    let t_val = m.bool(true);
                    let new_id = m.insts.len() as u32;
                    m.insts.push(Inst { ty, op: Op::Bin(Bin::Xor, c, t_val) });
                    let placed_pos = match c {
                        V::Inst(cid) if def_block[cid as usize] == b && def_pos[cid as usize] > 0 => {
                            let c_body_idx = def_pos[cid as usize] - 1;
                            insert_after.entry(c_body_idx).or_default().push(new_id);
                            def_pos[cid as usize]
                        }
                        _ => {
                            insert_head.push(new_id);
                            0
                        }
                    };
                    not_cache.insert(c, (V::Inst(new_id), placed_pos));
                    Some(V::Inst(new_id))
                };

                // Pattern 3: `select(c, u, a)` where single-use `u = and(a, b)` ->
                // `u = or(!c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && val_doms_u(c, u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                        && let Some(not_c) =
                            get_not_c(self, &mut not_cache, &mut insert_head, &mut insert_after, u)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, not_c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 4: `select(c, a, u)` where single-use `u = or(a, b)` ->
                // `u = and(!c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && val_doms_u(c, u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                        && let Some(not_c) =
                            get_not_c(self, &mut not_cache, &mut insert_head, &mut insert_after, u)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, not_c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 5 (distributive collapse, strictly cost-checked):
                // `select(c, op(k, x), op(k, y))` -> `op(k, select(c, x, y))`
                // for `op` in `{And, Or}` in all 4 operand orderings when at
                // least one of the two `and`/`or` arms has single-use.
                if let (V::Inst(u), V::Inst(v)) = (t, f)
                    && u != v
                    && u != id
                    && v != id
                    && !mutated[u as usize]
                    && !mutated[v as usize]
                    && (use_count[u as usize] == 1 || use_count[v as usize] == 1)
                    && self.insts[u as usize].ty == ty
                    && self.insts[v as usize].ty == ty
                    && let Op::Bin(op_u @ (Bin::And | Bin::Or), a0, a1) = self.insts[u as usize].op
                    && let Op::Bin(op_v, b0, b1) = self.insts[v as usize].op
                    && op_u == op_v
                {
                    let matched = if a0 == b0 {
                        Some((a0, a1, b1))
                    } else if a0 == b1 {
                        Some((a0, a1, b0))
                    } else if a1 == b0 {
                        Some((a1, a0, b1))
                    } else if a1 == b1 {
                        Some((a1, a0, b0))
                    } else {
                        None
                    };
                    if let Some((k, x, y)) = matched
                        && !self.is_undef(k)
                        && !self.is_undef(x)
                        && !self.is_undef(y)
                    {
                        let can_reuse = |slot: u32| -> bool {
                            use_count[slot as usize] == 1
                                && def_block[slot as usize] == b
                                && val_doms_u(c, slot)
                                && val_doms_u(x, slot)
                                && val_doms_u(y, slot)
                        };
                        if can_reuse(u) {
                            self.insts[u as usize].op = Op::Select(c, x, y);
                            self.insts[id as usize].op = Op::Bin(op_u, k, V::Inst(u));
                            mutated[u as usize] = true;
                            mutated[v as usize] = true;
                            mutated[id as usize] = true;
                            changed = true;
                        } else if can_reuse(v) {
                            self.insts[v as usize].op = Op::Select(c, x, y);
                            self.insts[id as usize].op = Op::Bin(op_u, k, V::Inst(v));
                            mutated[u as usize] = true;
                            mutated[v as usize] = true;
                            mutated[id as usize] = true;
                            changed = true;
                        } else {
                            let new_sel = self.insts.len() as u32;
                            self.insts.push(Inst { ty, op: Op::Select(c, x, y) });
                            insert_before.entry(idx).or_default().push(new_sel);
                            self.insts[id as usize].op = Op::Bin(op_u, k, V::Inst(new_sel));
                            mutated[u as usize] = true;
                            mutated[v as usize] = true;
                            mutated[id as usize] = true;
                            changed = true;
                        }
                    }
                }
            }

            if !insert_head.is_empty() || !insert_after.is_empty() || !insert_before.is_empty() {
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut next = Vec::with_capacity(
                    old.len()
                        + insert_head.len()
                        + insert_after.values().map(Vec::len).sum::<usize>()
                        + insert_before.values().map(Vec::len).sum::<usize>(),
                );
                next.extend_from_slice(&insert_head);
                for (pos, id) in old.into_iter().enumerate() {
                    if let Some(before) = insert_before.get(&pos) {
                        next.extend_from_slice(before);
                    }
                    next.push(id);
                    if let Some(after) = insert_after.get(&pos) {
                        next.extend_from_slice(after);
                    }
                }
                self.blocks[b].body = next;
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // 4. Thread single-predecessor empty trampolines `p -> e -> t` into
            //    PHI-bearing target blocks `t` when all five safety preconditions hold:
            //    (1) `e` is a live, empty, phi-free `Br(t)` (`e != 0`, `t != 0`, `t != e`,
            //        `!t.phis.is_empty()`) with unique live predecessor `p != e` ending in `CondBr`.
            //    (2) `p` is not already a predecessor of `t` (other arm != `t` and no PHI in `t`
            //        already references `p`).
            //    (3) `t` does not dominate `p` (prevents back-edge / shared-latch creation).
            //    (4) `p -> e -> t` does not exit any natural loop `h` that does not dominate `t`
            //        (preserves dedicated loop exits into multi-predecessor blocks).
            //    (5) Rewrite `p`'s terminator, update `(v, e) -> (v, p)` in `t`'s PHIs, and reap `e`.
            let phi_trampolines: Vec<(usize, usize)> = (1..n)
                .filter_map(|e| {
                    if reached[e]
                        && pred_count[e] == 1
                        && self.blocks[e].phis.is_empty()
                        && self.blocks[e].body.is_empty()
                        && let Some(Term::Br(t)) = self.blocks[e].term
                        && t != 0
                        && t != e
                        && reached[t]
                        && !self.blocks[t].phis.is_empty()
                    {
                        Some((e, t))
                    } else {
                        None
                    }
                })
                .collect();

            if !phi_trampolines.is_empty() {
                let (rpo, preds, idom) = self.analyze();
                let dominates = |a: usize, mut b: usize| loop {
                    if a == b {
                        return true;
                    }
                    if b == 0 || idom[b] == usize::MAX {
                        return false;
                    }
                    b = idom[b];
                };
                let mut latches: Vec<Vec<usize>> = vec![Vec::new(); n];
                for &h in &rpo {
                    for &u in &preds[h] {
                        if dominates(h, u) {
                            latches[h].push(u);
                        }
                    }
                }
                let mut vis_mark = vec![0u32; n];
                let mut vis_gen = 0u32;
                let mut stk: Vec<usize> = Vec::new();
                let mut exits_loop = |p: usize, t: usize| -> bool {
                    let mut h = p;
                    loop {
                        if dominates(h, t) {
                            return false;
                        }
                        if !latches[h].is_empty() {
                            if p == h {
                                return true;
                            }
                            vis_gen += 1;
                            vis_mark[h] = vis_gen;
                            stk.clear();
                            for &u in &latches[h] {
                                if u == p {
                                    return true;
                                }
                                if vis_mark[u] != vis_gen {
                                    vis_mark[u] = vis_gen;
                                    stk.push(u);
                                }
                            }
                            while let Some(cur) = stk.pop() {
                                for &pr in &preds[cur] {
                                    if pr == p {
                                        return true;
                                    }
                                    if vis_mark[pr] != vis_gen {
                                        vis_mark[pr] = vis_gen;
                                        stk.push(pr);
                                    }
                                }
                            }
                        }
                        if h == 0 || idom[h] == usize::MAX || idom[h] == h {
                            return false;
                        }
                        h = idom[h];
                    }
                };

                for (e, t) in phi_trampolines {
                    if !reached[e] || !reached[t] || preds[e].len() != 1 {
                        continue;
                    }
                    let p = preds[e][0];
                    if p == e || !reached[p] {
                        continue;
                    }
                    let Some(Term::CondBr(c, a, b)) = self.blocks[p].term else {
                        continue;
                    };
                    let (new_term, other) = if a == e && b != e {
                        (Term::CondBr(c, t, b), b)
                    } else if b == e && a != e {
                        (Term::CondBr(c, a, t), a)
                    } else {
                        continue;
                    };
                    if other == t {
                        continue;
                    }
                    let already_in_phi = self.blocks[t].phis.iter().any(|&phi| {
                        matches!(
                            &self.insts[phi as usize].op,
                            Op::Phi(inc) if inc.iter().any(|&(_, from)| from == p)
                        )
                    });
                    if already_in_phi {
                        continue;
                    }
                    if dominates(t, p) || exits_loop(p, t) {
                        continue;
                    }
                    self.blocks[p].term = Some(new_term);
                    for &phi in &self.blocks[t].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming.iter_mut() {
                                if *from == e {
                                    *from = p;
                                }
                            }
                        }
                    }
                    reached[e] = false;
                    self.blocks[e].term = None;
                    pred_count[e] = 0;
                    round = true;
                    any_changed = true;
                }
            }

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::optimise`]).
    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    /// Declares (or reuses) `dx.op.unary.f32(i32, f32) -> f32` and keeps
    /// `effects` in sync with `self.funcs`.
    fn ensure_dx_op_unary_f32(&mut self, effects: &mut Vec<Effect>) -> u32 {
        if let Some(&id) = self.func_ids.get("dx.op.unary.f32") {
            return id;
        }
        let i32t = self.int(32);
        let f32t = self.float();
        let fty = self.func_ty(f32t, vec![i32t, f32t]);
        self.ptr(fty);
        let V::Func(id) = self.function("dx.op.unary.f32", fty, Some(Attr::ReadNone), false) else {
            unreachable!()
        };
        while effects.len() <= id as usize {
            effects.push(Effect::Pure);
        }
        id
    }

    /// Rewrites `bitcast i32->f32 (and (bitcast f32->i32 f), 0x7fffffff)` into
    /// `dx.op.unary.f32(FAbs=6, f)`, which lowers to a 0-cycle `|x|` source
    /// modifier on both NVIDIA and AMD GPUs while leaving pure-`i32` NaN tests
    /// untouched.
    fn rewrite_int_fabs(&mut self, effects: &mut Vec<Effect>) -> bool {
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let reached = self.reached();
        let mut hits: Vec<(u32, V)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if self.insts[id as usize].ty != f32t {
                    continue;
                }
                let Op::Cast(Cast::Bitcast, V::Inst(and_id)) = self.insts[id as usize].op else {
                    continue;
                };
                let Op::Bin(Bin::And, a, bb) = self.insts[and_id as usize].op else {
                    continue;
                };
                let src = if self.int_k(bb) == Some((32, 0x7fff_ffff)) {
                    a
                } else if self.int_k(a) == Some((32, 0x7fff_ffff)) {
                    bb
                } else {
                    continue;
                };
                if let V::Inst(bc_id) = src
                    && let Op::Cast(Cast::Bitcast, f_val) = self.insts[bc_id as usize].op
                    && self.type_of(f_val) == f32t
                {
                    hits.push((id, f_val));
                }
            }
        }
        if hits.is_empty() {
            return false;
        }
        let unary_fn = self.ensure_dx_op_unary_f32(effects);
        let op6 = self.i32(6);
        for (id, f_val) in hits {
            self.insts[id as usize].op = Op::Call(unary_fn, vec![op6, f_val]);
        }
        true
    }

    /// Sinks pure entry-block `dx.op.loadInput.*` calls (and an optional
    /// single-use entry-block `bitcast`) down to the lowest common
    /// dominator of their uses outside every natural loop (and right before
    /// their earliest use inside the target block), slashing entry-to-use live
    /// ranges on heavy pixel shaders.
    ///
    /// When the module contains any quad-derivative or quad-shuffle op
    /// (`sample*`, `calculateLOD*`, `Deriv*(83..=86)`, `quadOp.*`,
    /// `quadReadLaneAt.*`), `loadInput.*` stays in block 0 (never sunk across
    /// divergent branches) and never crosses a block-0 `dx.op.discard`, so all
    /// 2x2 quad lanes interpolate valid attributes unconditionally.
    fn sink_pure_inputs(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let load_in_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.loadInput."))
            .collect();
        if !load_in_fn.iter().any(|&x| x) {
            return false;
        }

        let tree = self.dominator_tree();
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();

        let quad_fn: Vec<u8> = self
            .funcs
            .iter()
            .map(|f| {
                let n = f.name.as_str();
                if n.starts_with("dx.op.sample")
                    || n.starts_with("dx.op.calculateLOD")
                    || n.starts_with("dx.op.quadOp.")
                    || n.starts_with("dx.op.quadReadLaneAt.")
                    || n.starts_with("dx.op.waveReadLaneFirst.")
                    || n.starts_with("dx.op.waveReadLaneAt.")
                    || n.starts_with("dx.op.waveActive")
                    || n.starts_with("dx.op.wavePrefix")
                    || n.starts_with("dx.op.waveMultiPrefix")
                    || n.starts_with("dx.op.waveMatch")
                    || n == "dx.op.waveAllTrue"
                    || n == "dx.op.waveAnyTrue"
                {
                    1
                } else if n.starts_with("dx.op.unary.f") {
                    2
                } else {
                    0
                }
            })
            .collect();
        let discard_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.discard")
            .map(|i| i as u32);
        // Whole-shader pin (restoring `0cf32ef2` Blotch #1 invariant): if the
        // shader contains ANY quad/derivative/cross-lane-wave op or ANY
        // `dx.op.discard` in a non-entry block, pin ALL `loadInput.*` in block 0
        // so interpolated attributes never sink into divergent PS branches
        // (including through `alloca` or past non-0 `discard`).
        let mut has_quad_or_non0_discard = false;
        'scan_quad: for &b in &tree.order {
            for &id in &self.blocks[b].body {
                match &self.insts[id as usize].op {
                    Op::Call(f, args) => {
                        if Some(*f) == discard_fn && b != 0 {
                            has_quad_or_non0_discard = true;
                            break 'scan_quad;
                        }
                        let is_quad = match quad_fn[*f as usize] {
                            1 => true,
                            2 => matches!(args.first().and_then(|&v| self.int_k(v)), Some((_, 83..=86))),
                            _ => false,
                        };
                        if is_quad {
                            has_quad_or_non0_discard = true;
                            break 'scan_quad;
                        }
                    }
                    _ => {}
                }
            }
        }
        let first_discard_b0 = discard_fn.and_then(|df| {
            self.blocks[0]
                .body
                .iter()
                .enumerate()
                .find_map(|(pos, &id)| {
                    matches!(self.insts[id as usize].op, Op::Call(f, _) if f == df)
                        .then_some((pos, id))
                })
        });

        // Mark every block belonging to any natural loop so we never sink a
        // loadInput into a loop.
        let mut in_any_loop = vec![false; n_blocks];
        let mut lstack: Vec<usize> = Vec::new();
        let mut seen_loop = vec![false; n_blocks];
        for &u in &tree.order {
            for &h in successors(self.blocks[u].term).iter() {
                if h == 0 || !tree.dominates(h, u) {
                    continue;
                }
                seen_loop.fill(false);
                seen_loop[h] = true;
                in_any_loop[h] = true;
                if !seen_loop[u] {
                    seen_loop[u] = true;
                    in_any_loop[u] = true;
                    lstack.push(u);
                }
                while let Some(cur) = lstack.pop() {
                    for &p in &tree.preds[cur] {
                        if !seen_loop[p] {
                            seen_loop[p] = true;
                            in_any_loop[p] = true;
                            lstack.push(p);
                        }
                    }
                }
            }
        }

        // Collect all uses: for a PHI incoming `(v, pred_blk)` the SSA use
        // point is the end of `pred_blk` (position = usize::MAX); for a body
        // inst `u` at index `pos` in `b`, `(b, pos)`; for `CondBr`, `(b, usize::MAX)`.
        let mut use_sites: Vec<Vec<(usize, usize, u32)>> = vec![Vec::new(); n_insts];
        let mut body_pos = vec![usize::MAX; n_insts];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, pred_blk) in inc {
                        if pred_blk < n_blocks
                            && (pred_blk == 0 || tree.idom[pred_blk] != usize::MAX)
                            && let V::Inst(src) = v
                        {
                            use_sites[src as usize].push((pred_blk, usize::MAX, p));
                        }
                    }
                }
            }
            for (pos, &id) in self.blocks[b].body.iter().enumerate() {
                body_pos[id as usize] = pos;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_sites[src as usize].push((b, pos, id));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = self.blocks[b].term {
                use_sites[src as usize].push((b, usize::MAX, u32::MAX));
            }
        }

        // Identify entry-block `loadInput.*` candidates (and optional paired
        // single-use entry-block `bitcast`).
        let mut is_sunk = vec![false; n_insts];
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for &id in &self.blocks[0].body {
            let Op::Call(f, _) = self.insts[id as usize].op else {
                continue;
            };
            if !load_in_fn[f as usize] {
                continue;
            }
            // Check operands do not depend on another sunk instruction.
            let mut dep_sunk = false;
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && is_sunk[src as usize]
                {
                    dep_sunk = true;
                }
            });
            if dep_sunk {
                continue;
            }
            let sites = &use_sites[id as usize];
            if sites.is_empty() {
                continue;
            }
            // Pair with up to 2 single-use entry-block pure cast wrappers
            // (`bitcast`, `fpext`, `zext`), e.g. `loadInput.f16 -> bitcast i16 -> zext i32`
            // or `loadInput.f16 -> fpext f32 -> bitcast i32`, without crossing a block-0 `discard`.
            let before_discard_b0 =
                first_discard_b0.is_some_and(|(dpos, _)| body_pos[id as usize] < dpos);
            let mut chain = vec![id];
            let mut cur = id;
            for _ in 0..2 {
                let csites = &use_sites[cur as usize];
                if csites.len() == 1
                    && csites[0].0 == 0
                    && csites[0].2 != u32::MAX
                    && (!before_discard_b0
                        || first_discard_b0.is_none_or(|(dpos, _)| csites[0].1 < dpos))
                    && matches!(
                        self.insts[csites[0].2 as usize].op,
                        Op::Cast(Cast::Bitcast | Cast::FpExt | Cast::ZExt, V::Inst(s)) if s == cur
                    )
                    && !use_sites[csites[0].2 as usize].is_empty()
                {
                    let next = csites[0].2;
                    chain.push(next);
                    cur = next;
                } else {
                    break;
                }
            }
            for &cid in &chain {
                is_sunk[cid as usize] = true;
            }
            groups.push(chain);
        }
        if groups.is_empty() {
            return false;
        }

        // Compute sink destination `(target_block, anchor_inst_or_none)` for each group.
        let mut to_remove = vec![false; n_insts];
        let mut insert_before: FxHashMap<usize, Vec<(u32, Vec<u32>)>> = FxHashMap::default();
        let mut append_end: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
        let mut changed = false;

        for grp in groups {
            let root = grp[0];
            let leaf = *grp.last().expect("non-empty group");
            let sites = &use_sites[leaf as usize];
            if sites.is_empty() {
                continue;
            }
            let before_discard_b0 =
                first_discard_b0.is_some_and(|(dpos, _)| body_pos[root as usize] < dpos);
            let target = if has_quad_or_non0_discard || before_discard_b0 {
                0
            } else {
                let mut t = sites[0].0;
                for &(ub, _, _) in &sites[1..] {
                    t = tree.lca(t, ub);
                }
                while t != 0 && in_any_loop[t] {
                    t = tree.idom[t];
                }
                t
            };
            // Find the earliest body use in `target` (if any).
            let earliest_in_target = sites
                .iter()
                .filter(|&&(ub, pos, uid)| ub == target && pos != usize::MAX && uid != u32::MAX)
                .min_by_key(|&&(_, pos, _)| pos)
                .map(|&(_, pos, uid)| (pos, uid));

            if target == 0 {
                let leaf_pos = body_pos[leaf as usize];
                let sink_anchor = match (earliest_in_target, first_discard_b0) {
                    (Some((pos, _uid)), Some((dpos, did))) if leaf_pos < dpos && pos > dpos => {
                        Some((dpos, did))
                    }
                    (None, Some((dpos, did))) if leaf_pos < dpos => Some((dpos, did)),
                    (anchor, _) => anchor,
                };
                match sink_anchor {
                    Some((pos, anchor_uid)) => {
                        // Already adjacent right before its first use (or discard)? Skip.
                        if pos <= leaf_pos + 1 {
                            continue;
                        }
                        for &g in &grp {
                            to_remove[g as usize] = true;
                        }
                        insert_before.entry(0).or_default().push((anchor_uid, grp));
                        changed = true;
                    }
                    None => {
                        // All uses are in strictly dominated blocks or block-0 terminator.
                        if leaf_pos + 1 >= self.blocks[0].body.len() {
                            continue;
                        }
                        for &g in &grp {
                            to_remove[g as usize] = true;
                        }
                        append_end.entry(0).or_default().extend(grp);
                        changed = true;
                    }
                }
            } else {
                for &g in &grp {
                    to_remove[g as usize] = true;
                }
                match earliest_in_target {
                    Some((_, anchor_uid)) => {
                        insert_before.entry(target).or_default().push((anchor_uid, grp));
                    }
                    None => {
                        append_end.entry(target).or_default().extend(grp);
                    }
                }
                changed = true;
            }
        }

        if !changed {
            return false;
        }
        self.blocks[0].body.retain(|&id| !to_remove[id as usize]);
        for (blk_idx, pairs) in insert_before {
            let mut bmap: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
            for (anchor, grp) in pairs {
                bmap.entry(anchor).or_default().extend(grp);
            }
            let old = std::mem::take(&mut self.blocks[blk_idx].body);
            let mut next = Vec::with_capacity(old.len() + bmap.len());
            for id in old {
                if let Some(added) = bmap.get(&id) {
                    next.extend_from_slice(added);
                }
                next.push(id);
            }
            self.blocks[blk_idx].body = next;
        }
        for (blk_idx, tail) in append_end {
            self.blocks[blk_idx].body.extend(tail);
        }
        true
    }

    /// Retypes `i32` PHI and `select` nodes on float dataflow directly to
    /// `f32`, emitting boundary `bitcast` conversions only where an isolated
    /// component meets unretyped `i32` inputs or consumers. This prevents a
    /// single integer consumer or input in a shared VGPR component from
    /// rejecting hundreds of float PHIs, breaking `i32 <-> f32` bitcast walls
    /// and unlocking `FMad` fusion.
    fn retype_float_phis(&mut self) -> bool {
        let Some(i32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Int(32))
            .map(|i| Ty(i as u32))
        else {
            return false;
        };
        let Some(f32t) = self
            .types
            .iter()
            .position(|t| *t == TypeDef::Float)
            .map(|i| Ty(i as u32))
        else {
            return false;
        };

        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut inst_block = vec![usize::MAX; n_insts];
        let mut inst_is_phi = vec![false; n_insts];
        let mut is_cand = vec![false; n_insts];
        let mut init_cands: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                inst_block[p as usize] = b;
                inst_is_phi[p as usize] = true;
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    is_cand[p as usize] = true;
                    init_cands.push(p);
                }
            }
            for &id in &blk.body {
                inst_block[id as usize] = b;
                if self.insts[id as usize].ty == i32t
                    && matches!(self.insts[id as usize].op, Op::Select(_, _, _))
                {
                    is_cand[id as usize] = true;
                    init_cands.push(id);
                }
            }
        }
        if init_cands.is_empty() {
            return false;
        }

        let is_i32_resource_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                matches!(
                    f.name.as_str(),
                    "dx.op.rawBufferLoad.i32"
                        | "dx.op.cbufferLoadLegacy.i32"
                        | "dx.op.bufferLoad.i32"
                        | "dx.op.textureLoad.i32"
                        | "dx.op.loadInput.i32"
                )
            })
            .collect();
        let is_i32_resource_load = |m: &Self, v: V| -> bool {
            let V::Inst(src) = v else { return false };
            if inst_block[src as usize] == usize::MAX || m.insts[src as usize].ty != i32t {
                return false;
            }
            match &m.insts[src as usize].op {
                Op::Extract(V::Inst(ai), lane) if *lane < 4 => matches!(
                    &m.insts[*ai as usize].op,
                    Op::Call(f, _) if is_i32_resource_load_fn[*f as usize]
                ),
                Op::Call(f, _) => is_i32_resource_load_fn[*f as usize],
                _ => false,
            }
        };

        let is_bitcast_f32_to_i32 = |m: &Self, v: V| -> Option<V> {
            let V::Inst(src) = v else { return None };
            match m.insts[src as usize].op {
                Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => Some(f_val),
                _ => None,
            }
        };
        let is_bitcast_i32_to_f32 = |m: &Self, uid: u32, pid: u32| -> bool {
            matches!(
                m.insts[uid as usize].op,
                Op::Cast(Cast::Bitcast, V::Inst(src)) if src == pid && m.insts[uid as usize].ty == f32t
            )
        };
        let val_ok_for_f32_node = |m: &Self, v: V| -> bool {
            match v {
                V::Inst(src) => inst_block[src as usize] != usize::MAX && m.insts[src as usize].ty == i32t,
                V::Const(c) => match m.consts[c as usize].1 {
                    Const::Int(bits) => {
                        let b32 = bits as u32;
                        !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
                    }
                    Const::Undef => true,
                    _ => false,
                },
                _ => false,
            }
        };

        // Reject any candidate that directly carries an sNaN `Const::Int` or
        // non-inst/non-const operand.
        for &p in &init_cands {
            let ok = match &self.insts[p as usize].op {
                Op::Phi(inc) => inc.iter().all(|&(v, _)| val_ok_for_f32_node(self, v)),
                Op::Select(_, t, f) => {
                    val_ok_for_f32_node(self, *t) && val_ok_for_f32_node(self, *f)
                }
                _ => false,
            };
            if !ok {
                is_cand[p as usize] = false;
            }
        }

        // Build candidate graph and user lists across reachable blocks.
        let mut all_users: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut cand_consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut cand_inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            all_users.entry(src).or_default().push(p);
                            if is_cand[p as usize] {
                                cand_consumers.entry(src).or_default().push(p);
                                cand_inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                if is_cand[id as usize]
                    && let Op::Select(_, t, f) = self.insts[id as usize].op
                {
                    for v in [t, f] {
                        if let V::Inst(src) = v
                            && is_cand[src as usize]
                        {
                            all_users.entry(src).or_default().push(id);
                            cand_consumers.entry(src).or_default().push(id);
                            cand_inputs.entry(id).or_default().push(src);
                        }
                    }
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && is_cand[src as usize]
                    {
                        all_users.entry(src).or_default().push(id);
                    }
                });
            }
        }

        // Step A: Keep only candidates that can reach a `bitcast i32 -> f32` consumer.
        let mut to_float = vec![false; n_insts];
        let mut rq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if !is_cand[p as usize] {
                continue;
            }
            if all_users
                .get(&p)
                .is_some_and(|us| us.iter().any(|&u| is_bitcast_i32_to_f32(self, u, p)))
            {
                to_float[p as usize] = true;
                rq.push_back(p);
            }
        }
        while let Some(q) = rq.pop_front() {
            for &src in cand_inputs.get(&q).into_iter().flatten() {
                if is_cand[src as usize] && !to_float[src as usize] {
                    to_float[src as usize] = true;
                    rq.push_back(src);
                }
            }
        }
        for &p in &init_cands {
            is_cand[p as usize] &= to_float[p as usize];
        }

        // Step B: Prune pure-integer candidates (nodes neither forward-reachable
        // from a `bitcast f32 -> i32` nor exclusively fed by
        // `{cand, bitcast f32->i32, i32_resource_load, const/undef}`).
        let mut from_float = vec![false; n_insts];
        let mut fq = std::collections::VecDeque::new();
        for &p in &init_cands {
            if !is_cand[p as usize] {
                continue;
            }
            let has_f32_in = match &self.insts[p as usize].op {
                Op::Phi(inc) => inc.iter().any(|&(v, _)| is_bitcast_f32_to_i32(self, v).is_some()),
                Op::Select(_, t, f) => {
                    is_bitcast_f32_to_i32(self, *t).is_some()
                        || is_bitcast_f32_to_i32(self, *f).is_some()
                }
                _ => false,
            };
            if has_f32_in {
                from_float[p as usize] = true;
                fq.push_back(p);
            }
        }
        while let Some(src) = fq.pop_front() {
            for &q in cand_consumers.get(&src).into_iter().flatten() {
                if is_cand[q as usize] && !from_float[q as usize] {
                    from_float[q as usize] = true;
                    fq.push_back(q);
                }
            }
        }
        loop {
            let mut dropped = false;
            for &p in &init_cands {
                if !is_cand[p as usize] || from_float[p as usize] {
                    continue;
                }
                let clean_in = |v: V| -> bool {
                    match v {
                        V::Inst(src) => {
                            is_cand[src as usize]
                                || is_bitcast_f32_to_i32(self, v).is_some()
                                || is_i32_resource_load(self, v)
                        }
                        V::Const(_) => true,
                        _ => false,
                    }
                };
                let ok = match &self.insts[p as usize].op {
                    Op::Phi(inc) => inc.iter().all(|&(v, _)| clean_in(v)),
                    Op::Select(_, t, f) => clean_in(*t) && clean_in(*f),
                    _ => false,
                };
                if !ok {
                    is_cand[p as usize] = false;
                    dropped = true;
                }
            }
            if !dropped {
                break;
            }
        }

        // Step C: Evaluate profitability per weakly connected component of
        // surviving candidates (`saved > added`, or `saved == added && saved > 0`
        // for components containing a PHI with float boundary).
        let mut comp_seen = vec![false; n_insts];
        let mut comp_nodes: Vec<u32> = Vec::new();
        let mut cstack: Vec<u32> = Vec::new();
        for &seed in &init_cands {
            if !is_cand[seed as usize] || comp_seen[seed as usize] {
                continue;
            }
            comp_nodes.clear();
            comp_seen[seed as usize] = true;
            cstack.push(seed);
            while let Some(u) = cstack.pop() {
                comp_nodes.push(u);
                for &v in cand_inputs.get(&u).into_iter().flatten() {
                    if is_cand[v as usize] && !comp_seen[v as usize] {
                        comp_seen[v as usize] = true;
                        cstack.push(v);
                    }
                }
                for &v in cand_consumers.get(&u).into_iter().flatten() {
                    if is_cand[v as usize] && !comp_seen[v as usize] {
                        comp_seen[v as usize] = true;
                        cstack.push(v);
                    }
                }
            }

            let mut saved_in_bc: FxHashMap<u32, ()> = FxHashMap::default();
            let mut saved_out_bc: FxHashMap<u32, ()> = FxHashMap::default();
            let mut added_in_src: FxHashMap<u32, ()> = FxHashMap::default();
            let mut added_out_nodes: usize = 0;
            let mut has_float_phi = false;

            for &p in &comp_nodes {
                let mut inspect_in = |v: V| {
                    if let V::Inst(src) = v {
                        if is_cand[src as usize] {
                            return;
                        }
                        if is_bitcast_f32_to_i32(self, v).is_some() {
                            saved_in_bc.insert(src, ());
                            if inst_is_phi[p as usize] {
                                has_float_phi = true;
                            }
                        } else {
                            added_in_src.insert(src, ());
                        }
                    }
                };
                match &self.insts[p as usize].op {
                    Op::Phi(inc) => {
                        for &(v, _) in inc {
                            inspect_in(v);
                        }
                    }
                    Op::Select(_, t, f) => {
                        inspect_in(*t);
                        inspect_in(*f);
                    }
                    _ => {}
                }
                let mut needs_out_bc = false;
                for &u in all_users.get(&p).into_iter().flatten() {
                    if is_cand[u as usize] {
                        continue;
                    }
                    if is_bitcast_i32_to_f32(self, u, p) {
                        saved_out_bc.insert(u, ());
                        if inst_is_phi[p as usize] {
                            has_float_phi = true;
                        }
                    } else {
                        needs_out_bc = true;
                    }
                }
                if needs_out_bc {
                    added_out_nodes += 1;
                }
            }

            let saved = saved_in_bc.len() + saved_out_bc.len();
            let added = added_in_src.len() + added_out_nodes;
            let profitable = saved > added || (saved == added && saved > 0 && has_float_phi);
            if !profitable {
                for &p in &comp_nodes {
                    is_cand[p as usize] = false;
                }
            }
        }

        let mut cand_list: Vec<u32> = init_cands
            .iter()
            .copied()
            .filter(|&p| is_cand[p as usize])
            .collect();
        if cand_list.is_empty() {
            return false;
        }
        cand_list.sort_unstable();

        // Replace eliminated `bitcast i32 -> f32` users with the retyped `p`,
        // and prepare boundary `bitcast f32 -> i32` values for retyped `p`
        // nodes that also have unretyped `i32` consumers.
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut out_bc_for_cand: FxHashMap<u32, V> = FxHashMap::default();
        let mut insert_head: FxHashMap<usize, Vec<u32>> = FxHashMap::default();
        let mut insert_after: FxHashMap<usize, Vec<(u32, u32)>> = FxHashMap::default();

        for &p in &cand_list {
            let mut needs_out_bc = false;
            if let Some(users) = all_users.get(&p) {
                for &u in users {
                    if is_cand[u as usize] {
                        continue;
                    }
                    if is_bitcast_i32_to_f32(self, u, p) {
                        repl[u as usize] = Some(V::Inst(p));
                    } else {
                        needs_out_bc = true;
                    }
                }
            }
            if needs_out_bc {
                let bc_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i32t,
                    op: Op::Cast(Cast::Bitcast, V::Inst(p)),
                });
                out_bc_for_cand.insert(p, V::Inst(bc_id));
                let blk_idx = inst_block[p as usize];
                if inst_is_phi[p as usize] {
                    insert_head.entry(blk_idx).or_default().push(bc_id);
                } else {
                    insert_after.entry(blk_idx).or_default().push((p, bc_id));
                }
            }
        }

        let mut in_bc: FxHashMap<u32, V> = FxHashMap::default();
        let mut map_input = |m: &mut Self, v: V| -> V {
            match v {
                V::Inst(src) if is_cand[src as usize] => V::Inst(src),
                V::Inst(src) => match m.insts[src as usize].op {
                    Op::Cast(Cast::Bitcast, f_val) if m.type_of(f_val) == f32t => {
                        resolve(&repl, f_val)
                    }
                    _ => {
                        // Unretyped `i32` input: emit one `bitcast i32 -> f32`
                        // right after `src` (at head of `src`'s block body if
                        // `src` is a PHI) so it dominates all uses.
                        if let Some(&bc) = in_bc.get(&src) {
                            bc
                        } else {
                            let bc_id = m.insts.len() as u32;
                            m.insts.push(Inst {
                                ty: f32t,
                                op: Op::Cast(Cast::Bitcast, V::Inst(src)),
                            });
                            let bc = V::Inst(bc_id);
                            in_bc.insert(src, bc);
                            let blk_idx = inst_block[src as usize];
                            if inst_is_phi[src as usize] {
                                insert_head.entry(blk_idx).or_default().push(bc_id);
                            } else {
                                insert_after.entry(blk_idx).or_default().push((src, bc_id));
                            }
                            bc
                        }
                    }
                },
                V::Const(c) => match m.consts[c as usize].1 {
                    Const::Int(bits) => m.f32(bits as u32),
                    Const::Undef => m.undef(f32t),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            }
        };

        let mut new_ops: Vec<(u32, Op)> = Vec::with_capacity(cand_list.len());
        for &p in &cand_list {
            match self.insts[p as usize].op.clone() {
                Op::Phi(inc) => {
                    let mut next_inc = Vec::with_capacity(inc.len());
                    for (v, pred_blk) in inc {
                        let mapped = map_input(self, v);
                        next_inc.push((mapped, pred_blk));
                    }
                    new_ops.push((p, Op::Phi(next_inc)));
                }
                Op::Select(c, t, f) => {
                    let mt = map_input(self, t);
                    let mf = map_input(self, f);
                    new_ops.push((p, Op::Select(c, mt, mf)));
                }
                _ => {}
            }
        }
        for (p, next_op) in new_ops {
            self.insts[p as usize].ty = f32t;
            self.insts[p as usize].op = next_op;
        }
        for (blk_idx, heads) in insert_head {
            let old = std::mem::take(&mut self.blocks[blk_idx].body);
            let mut next = Vec::with_capacity(heads.len() + old.len());
            next.extend(heads);
            next.extend(old);
            self.blocks[blk_idx].body = next;
        }
        for (blk_idx, pairs) in insert_after {
            let mut after_map: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
            for (after_id, new_id) in pairs {
                after_map.entry(after_id).or_default().push(new_id);
            }
            let old = std::mem::take(&mut self.blocks[blk_idx].body);
            let mut next = Vec::with_capacity(old.len() + after_map.len());
            for id in old {
                next.push(id);
                if let Some(added) = after_map.get(&id) {
                    next.extend_from_slice(added);
                }
            }
            self.blocks[blk_idx].body = next;
        }
        for blk in &mut self.blocks {
            blk.body
                .retain(|&id| (id as usize) >= repl.len() || repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let is_old_non_cand = (i as usize) < n_insts && !is_cand[i as usize];
                map_operands(&mut insts[i as usize].op, |v| {
                    if let V::Inst(id) = v {
                        if (id as usize) >= repl.len() {
                            v
                        } else if is_old_non_cand && let Some(&bc) = out_bc_for_cand.get(&id) {
                            bc
                        } else {
                            resolve(&repl, v)
                        }
                    } else {
                        resolve(&repl, v)
                    }
                });
            }
        }
        true
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        let is_16bit = |t: Ty| matches!(self.types[t.0 as usize], TypeDef::Half | TypeDef::Int(16));
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_16bit |= is_16bit(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let vt = self.type_of(v);
                    u.int64 |= wide(vt);
                    u.native_16bit |= is_16bit(vt);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    pub(crate) fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<RefKey> {
        let inst = &insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (p, a, b) = canonical_cmp(*p, *a, *b);
                RefKey::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => RefKey::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, duplicate Calls/Geps)
        // plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                let a = vals[(k % 6) as usize];
                let b = vals[((k + 1) % 6) as usize];
                let (pred, x, y) = match k % 4 {
                    0 => (pred::EQ, b, a),
                    1 => (pred::IUGT, b, a),
                    2 => (pred::OGT, b, a),
                    _ => (pred::IULT, a, b),
                };
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred, x, y) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[0], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(&insts, &types, idx);
                match (set.get_or_insert(&insts, &types, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(ALL);
            m2.optimise(ALL);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    /// The dominator tree `optimise` keeps across `merge` rounds (until `prune` makes a branch
    /// go one way) writes the module a tree made anew for every round writes.
    #[test]
    fn a_tree_kept_across_rounds_writes_what_a_fresh_tree_writes() {
        for seed in 0..60u64 {
            let mut kept = build_random_module(seed);
            kept.optimise(ALL);
            let mut fresh = build_random_module(seed);
            let effects = fresh.effects();
            let mut cheap = FxHashMap::default();
            let mut dead_clean = false;
            for _ in 0..8 {
                let mut changed = fresh.hoist_handles();
                changed |= fresh.factor_select_i1();
                changed |= fresh.merge(ALL, &effects, &mut None);
                changed |= fresh.coalesce_raw_loads(&effects);
                changed |= fresh.retype_float_phis();
                changed |= fresh.simplify_guarded_uses();
                let pruned = fresh.prune();
                changed |= pruned;
                if changed {
                    dead_clean = false;
                }
                let reached = if !dead_clean {
                    dead_clean = true;
                    Some(fresh.drop_dead_insts(&effects))
                } else {
                    None
                };
                let simplified = fresh.simplify_cfg(reached);
                if simplified {
                    dead_clean = false;
                }
                changed |= simplified;
                changed |= fresh.licm(&effects, &mut cheap).unwrap_or(false);
                if !changed {
                    break;
                }
            }
            if !dead_clean {
                fresh.drop_dead_insts(&effects);
            }
            fresh.drop_unused_functions();
            fresh.drop_unused_tables();
            kept.single_latches();
            fresh.single_latches();
            assert_eq!(kept.write(), fresh.write(), "seed {seed}");
        }
    }

    /// [`REUSE`] of joins: in each of two sibling blocks, `b` is `a` and `d` is `c`. The first
    /// block walked takes its keys from nothing and finds `b` before making `c`'s; the second
    /// takes back the first's keys. Both leave a key holding values, so each must start empty.
    #[test]
    fn joins_of_sibling_blocks_reuse_keys_and_start_each_one_empty() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let ks: Vec<V> = (0..7).map(|n| k.m.i32(n)).collect();
        let reads: Vec<V> = (0..4).map(|n| k.m.call(k.b, k.reads, vec![ks[n], ks[n]])).collect();
        let c0 = k.m.cmp(k.b, pred::IULT, reads[0], reads[1]);
        let (p, q, j1, j2) = (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c0, p, q));
        let cp = k.m.cmp(p, pred::IULT, reads[1], reads[2]);
        k.m.terminate(p, Term::CondBr(cp, j1, j2));
        let cq = k.m.cmp(q, pred::IULT, reads[2], reads[3]);
        k.m.terminate(q, Term::CondBr(cq, j1, j2));
        let mut joins = Vec::new();
        for (j, (x, y, z, w)) in [
            (j1, (reads[0], reads[1], reads[2], reads[3])),
            (j2, (reads[3], reads[2], reads[1], reads[0])),
        ] {
            let ab = [k.m.phi(j, i32t), k.m.phi(j, i32t)];
            let cd = [k.m.phi(j, i32t), k.m.phi(j, i32t)];
            for &phi in &ab {
                k.m.set_phi(phi, vec![(x, p), (y, q)]);
            }
            for &phi in &cd {
                k.m.set_phi(phi, vec![(z, p), (w, q)]);
            }
            k.m.call(j, k.writes, ab.to_vec());
            k.m.call(j, k.writes, cd.to_vec());
            k.m.terminate(j, Term::Ret);
            joins.push((j, ab, cd));
        }
        let effects = k.m.effects();
        let tree = k.m.dominator_tree();
        assert_eq!(tree.children[k.b].iter().filter(|c| [j1, j2].contains(c)).count(), 2);
        // In the order the walk takes them.
        joins.sort_by_key(|&(j, ..)| tree.order.iter().position(|&o| o == j));

        assert!(k.m.merge(REUSE, &effects, &mut Some(tree)));
        let id = |v: V| match v {
            V::Inst(i) => i,
            _ => panic!("expected a phi"),
        };
        let left: Vec<_> = joins.iter().map(|&(j, ..)| k.m.blocks[j].phis.clone()).collect();
        let want: Vec<_> = joins.iter().map(|&(_, [a, _], [c, _])| vec![id(a), id(c)]).collect();
        assert_eq!(left, want, "phis left in the blocks walked first and second");
        for &(j, [a, _], [c, _]) in &joins {
            assert_eq!(stores(&k.m, j), [[a, a], [c, c]], "block {j}");
        }
        k.m.write();
    }

    /// A branch [`FOLD`] makes go one way leaves the block it went to with one way in, from a
    /// branch on `c`; the next round's walk must know `c` there ([`FACTS`]), which a dominator
    /// tree kept from before the branch went one way (two ways in) does not.
    #[test]
    fn a_branch_gone_one_way_leaves_facts_to_the_next_rounds_tree() {
        let mut k = kit();
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let yes = k.m.bool(true);
        let (a, dead, b, e, b_then, b_else) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        // `entry -> a | dead`, on a constant: `prune` drops `dead -> b`, leaving `a -> b` alone.
        k.m.terminate(k.b, Term::CondBr(yes, a, dead));
        k.m.terminate(dead, Term::Br(b));
        let c = k.m.cmp(a, pred::IULT, x, y);
        k.m.terminate(a, Term::CondBr(c, b, e));
        k.m.call(e, k.writes, vec![x, k0]);
        k.m.terminate(e, Term::Ret);
        // In `b`, `c` holds: its own branch on `c` goes to `b_then`.
        k.m.terminate(b, Term::CondBr(c, b_then, b_else));
        k.m.call(b_then, k.writes, vec![x, k1]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![y, k2]);
        k.m.terminate(b_else, Term::Ret);
        assert_eq!(k.m.dominator_tree().preds[b].len(), 2);

        k.m.optimise(FOLD | FACTS);
        let reached = k.m.reached();
        assert!(!reached[dead]);
        assert!(!reached[b_else], "c holds in b once b has one way in");
        assert!(reached[e]);
        k.m.write();
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    /// Two equal indices, one for a handle marked non-uniform and one for a handle that is
    /// not (when `second_non_uniform` is false): the index arguments of the two handles after
    /// [`REUSE`].
    fn handle_indices(second_non_uniform: bool) -> (V, V) {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let bool_t = m.int(1);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, bool_t, bool_t]);
        m.ptr(heap_ty);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (k95, k0, k1, k218) = (m.i32(95), m.i32(0), m.i32(1), m.i32(218));
        let (no, yes) = (m.bool(false), m.bool(true));
        let lane = m.call(b, tid, vec![k95, k0]);
        let a = m.bin(b, Bin::Add, lane, k1);
        let first = m.call(b, heap, vec![k218, a, no, yes]);
        let again = m.bin(b, Bin::Add, lane, k1);
        let flag = m.bool(second_non_uniform);
        let second = m.call(b, heap, vec![k218, again, no, flag]);
        m.call(b, sink, vec![k0, first, second]);
        m.terminate(b, Term::Ret);
        m.optimise(REUSE);
        let index = |m: &Module, h: V| {
            let V::Inst(i) = h else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else { panic!() };
            args[1]
        };
        (index(&m, first), index(&m, second))
    }

    /// The index of each of three heap handles made from one value computed three times, the
    /// handles' non-uniform marks `flags`, after [`REUSE`].
    fn three_handle_indices(flags: [bool; 3]) -> [V; 3] {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid = m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);
        let bool_t = m.int(1);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, bool_t, bool_t]);
        m.ptr(heap_ty);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (k95, k0, k1, k218) = (m.i32(95), m.i32(0), m.i32(1), m.i32(218));
        let no = m.bool(false);
        let lane = m.call(b, tid, vec![k95, k0]);
        let mut handles = Vec::new();
        for flag in flags {
            let index = m.bin(b, Bin::Add, lane, k1);
            let flag = m.bool(flag);
            handles.push(m.call(b, heap, vec![k218, index, no, flag]));
        }
        m.call(b, sink, vec![k0, handles[0], handles[1], handles[2]]);
        m.terminate(b, Term::Ret);
        m.optimise(REUSE);
        let index = |m: &Module, h: V| {
            let V::Inst(i) = h else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else { panic!() };
            args[1]
        };
        [index(&m, handles[0]), index(&m, handles[1]), index(&m, handles[2])]
    }

    /// The index of the first heap handle of each group, after [`REUSE`]: each group is one
    /// computation of the same value, indexing a heap handle per entry of the group, each
    /// non-uniform as the entry says.
    fn grouped_handle_indices(groups: &[&[bool]]) -> Vec<V> {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid = m.function(
            "dx.op.threadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );
        let bool_t = m.int(1);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, bool_t, bool_t]);
        m.ptr(heap_ty);
        let heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (k95, k0, k1, k218) = (m.i32(95), m.i32(0), m.i32(1), m.i32(218));
        let no = m.bool(false);
        let lane = m.call(b, tid, vec![k95, k0]);
        let mut firsts = Vec::new();
        for group in groups {
            let index = m.bin(b, Bin::Add, lane, k1);
            for (n, &flag) in group.iter().enumerate() {
                let flag = m.bool(flag);
                let handle = m.call(b, heap, vec![k218, index, no, flag]);
                m.call(b, sink, vec![k0, handle]);
                if n == 0 {
                    firsts.push(handle);
                }
            }
        }
        m.terminate(b, Term::Ret);
        m.optimise(REUSE);
        firsts
            .into_iter()
            .map(|h| {
                let V::Inst(i) = h else { panic!() };
                let Op::Call(_, args) = &m.insts[i as usize].op else {
                    panic!()
                };
                args[1]
            })
            .collect()
    }

    /// A value that indexes both kinds already merges with an equal value of one kind, in
    /// either order: no value comes to index both kinds that did not before. Two values of one
    /// kind each, the kinds different, stay apart.
    #[test]
    fn an_index_of_both_kinds_takes_an_equal_one_of_either_kind() {
        let (u, n) = (false, true);
        for later in [u, n] {
            let i = grouped_handle_indices(&[&[u, n], &[later]]);
            assert_eq!(i[0], i[1], "both kinds first, then non-uniform {later}");
            let i = grouped_handle_indices(&[&[later], &[u, n]]);
            assert_eq!(i[0], i[1], "non-uniform {later} first, then both kinds");
        }
        let i = grouped_handle_indices(&[&[u], &[n]]);
        assert_ne!(i[0], i[1], "one kind each stay apart");
    }

    /// Two heap handles indexed by lane 0 of two equal raw buffer loads, the second handle
    /// non-uniform when `second_non_uniform`: the index arguments after `passes`. The raw
    /// load reuse may make the loads one; the indices are what [`Module::merge`] keeps apart.
    fn raw_load_indices(second_non_uniform: bool, passes: u32) -> (V, V) {
        let mut m = Module::default();
        let (i32t, i8t, void) = (m.int(32), m.int(8), m.void());
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let bool_t = m.int(1);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, bool_t, bool_t]);
        m.ptr(heap_ty);
        let heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let load_ty = m.func_ty(res_ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(load_ty);
        let load = m.function(
            "dx.op.rawBufferLoad.i32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let b = m.new_block();
        let (k139, k0, k218, k4) = (m.i32(139), m.i32(0), m.i32(218), m.i32(4));
        let (mask, no) = (m.i8(1), m.bool(false));
        let table = m.call(b, heap, vec![k218, k0, no, no]);
        let first_load = m.call(b, load, vec![k139, table, k0, k0, mask, k4]);
        let first_index = m.extract(b, first_load, 0);
        let first = m.call(b, heap, vec![k218, first_index, no, no]);
        let second_load = m.call(b, load, vec![k139, table, k0, k0, mask, k4]);
        let second_index = m.extract(b, second_load, 0);
        let flag = m.bool(second_non_uniform);
        let second = m.call(b, heap, vec![k218, second_index, no, flag]);
        m.call(b, sink, vec![k0, first, second]);
        m.terminate(b, Term::Ret);
        m.optimise(passes);
        let index = |m: &Module, h: V| {
            let V::Inst(i) = h else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else {
                panic!()
            };
            args[1]
        };
        (index(&m, first), index(&m, second))
    }

    #[test]
    fn indices_read_from_one_raw_load_stay_apart_by_kind() {
        // The loads may be joined (raw load reuse, block reads); the uniform and the
        // non-uniform index made from them stay two values.
        for passes in [REUSE | LOADS, MODULE] {
            let (a, b) = raw_load_indices(true, passes);
            assert_ne!(a, b, "passes {passes:#x}");
            // Of one kind: one value.
            let (a, b) = raw_load_indices(false, passes);
            assert_eq!(a, b, "passes {passes:#x}");
        }
    }

    #[test]
    fn indices_of_one_kind_still_merge_after_one_of_the_other_kind() {
        // Uniform, then two non-uniform: the two non-uniform indices are one value, apart from
        // the uniform one (not one value each).
        let [u, n1, n2] = three_handle_indices([false, true, true]);
        assert_ne!(u, n1);
        assert_eq!(n1, n2);
        // The other way round.
        let [n, u1, u2] = three_handle_indices([true, false, false]);
        assert_ne!(n, u1);
        assert_eq!(u1, u2);
        // All of one kind: one value.
        let [a, b, c] = three_handle_indices([true, true, true]);
        assert!(a == b && b == c);
    }

    #[test]
    fn the_index_of_a_non_uniform_heap_handle_is_kept_apart_from_an_equal_uniform_one() {
        // A size query's handle and the loads' handle of one buffer (amdxc64 crash).
        let (a, b) = handle_indices(false);
        assert_ne!(a, b);
        // Of one kind: merged as before.
        let (a, b) = handle_indices(true);
        assert_eq!(a, b);
    }

    /// The FOLD pass must not collapse equal phis into one value when their heap handles
    /// use different index kinds. The first collapse also has to carry its kind to the
    /// replacement instruction so the second phi can see the conflict.
    fn folded_handle_indices(flags: [bool; 2]) -> (V, V, V) {
        let mut k = kit();
        let heap = heap_fns(&mut k.m);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(cond, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));

        let i32t = k.m.int(32);
        let first = k.m.phi(join, i32t);
        k.m.set_phi(first, vec![(x, then), (x, other)]);
        let second = k.m.phi(join, i32t);
        k.m.set_phi(second, vec![(x, then), (x, other)]);

        let flag = |non_uniform| if non_uniform { heap.yes } else { heap.no };
        let first_handle = k.m.call(
            join,
            heap.heap,
            vec![heap.op_heap, first, heap.no, flag(flags[0])],
        );
        let second_handle = k.m.call(
            join,
            heap.heap,
            vec![heap.op_heap, second, heap.no, flag(flags[1])],
        );
        k.m.call(join, k.writes, vec![first_handle, one]);
        k.m.call(join, k.writes, vec![second_handle, two]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(FOLD);

        let index = |m: &Module, handle: V| {
            let V::Inst(i) = handle else { panic!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else {
                panic!()
            };
            args[1]
        };
        (index(&k.m, first_handle), index(&k.m, second_handle), x)
    }

    #[test]
    fn fold_keeps_equal_heap_index_phis_apart_by_kind() {
        for flags in [[false, true], [true, false]] {
            let (a, b, x) = folded_handle_indices(flags);
            assert_ne!(a, b, "flags {flags:?}");
            assert_ne!(
                a == x,
                b == x,
                "exactly one mixed-kind phi should fold: {flags:?}"
            );
        }
        for flags in [[false, false], [true, true]] {
            let (a, b, x) = folded_handle_indices(flags);
            assert_eq!(a, b, "flags {flags:?}");
            assert_eq!(
                a, x,
                "same-kind phis should fold to their common input: {flags:?}"
            );
        }
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        then: usize,
        other: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            then,
            other,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    fn home(m: &Module, v: V) -> Option<usize> {
        let V::Inst(i) = v else { return None };
        (0..m.blocks.len()).find(|&b| m.blocks[b].body.contains(&i))
    }

    fn written(m: &Module) -> usize {
        m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
    }

    /// `b -> head (counted to 8, its own latch) -> exit`; the loop's header
    /// and its counter.
    fn counted(m: &mut Module, b: usize) -> (usize, V) {
        let i32t = m.int(32);
        let (zero, one, eight) = (m.i32(0), m.i32(1), m.i32(8));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let count = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let more = m.cmp(head, pred::IULT, next, eight);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.terminate(exit, Term::Ret);
        (head, count)
    }

    /// [`HOIST`]: the `dx.op` functions and constants a heap handle is
    /// made with.
    struct Heap {
        cb: V,
        clamp: V,
        heap: V,
        ann: V,
        op_cb: V,
        op_umin: V,
        op_heap: V,
        op_ann: V,
        props: V,
        no: V,
        yes: V,
    }

    fn heap_fns(m: &mut Module) -> Heap {
        let (i32t, i1t) = (m.int(32), m.int(1));
        let f3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f3);
        let fh = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        m.ptr(fh);
        Heap {
            cb: m.function("dx.op.cbufferLoadLegacy.i32", f3, Some(Attr::ReadOnly), false),
            clamp: m.function("dx.op.binary.i32", f3, Some(Attr::ReadNone), false),
            heap: m.function("dx.op.createHandleFromHeap", fh, Some(Attr::ReadNone), false),
            ann: m.function("dx.op.annotateHandle", f3, Some(Attr::ReadNone), false),
            op_cb: m.i32(59),
            op_umin: m.i32(40),
            op_heap: m.i32(218),
            op_ann: m.i32(216),
            props: m.i32(1),
            no: m.bool(false),
            yes: m.bool(true),
        }
    }

    /// A uniform heap handle in `b` indexed by an entry-block `cbuffer[row]`
    /// plus 4, clamped to 63, annotated and stored. The CBV load is already
    /// available above the branch; only its pure index computations move.
    fn heap_handle(m: &mut Module, h: &Heap, b: usize, row: V, writes: V) -> [V; 5] {
        let (slot, off, limit) = (m.i32(0), m.i32(4), m.i32(63));
        let r = m.call(0, h.cb, vec![h.op_cb, slot, row]);
        let sum = m.bin(b, Bin::Add, r, off);
        let idx = m.call(b, h.clamp, vec![h.op_umin, sum, limit]);
        let handle = m.call(b, h.heap, vec![h.op_heap, idx, h.no, h.no]);
        let ann = m.call(b, h.ann, vec![h.op_ann, handle, h.props]);
        m.call(b, writes, vec![ann, off]);
        [r, sum, idx, handle, ann]
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert_eq!(load_count, 2, "cross-block duplicate LDS load after store must reuse");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        // `z` is a single-predecessor empty trampoline to `t` and threads to `k.b -> t`.
        assert_eq!(inc, &[(x, b), (y, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn optimise_single_pass_flags_do_not_panic() {
        for flag in [DEAD, FOLD, FIRST, HOIST, 0] {
            let mut m = build_random_module(7);
            m.optimise(flag);
            m.write();
        }
    }

    #[test]
    fn optimise_is_idempotent_with_cfg_simplification() {
        for seed in 0..30u64 {
            let mut m = build_random_module(seed);
            m.optimise(ALL);
            let b1 = m.write();
            m.optimise(ALL);
            let b2 = m.write();
            assert_eq!(b1, b2, "optimise(ALL) not idempotent on seed {seed}");
        }
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_eliminates_loop_bitcasts_preserves_bits_and_validates() {
        // 1. Unit IR: i32 PHI carrying Bitcast(f32 -> i32), -0.0, denormal, and qNaN retypes to f32.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_nzero, k_denorm, k_nan) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x8000_0000),
            k.m.i32(0x0000_0001),
            k.m.i32(0x7fc0_0001),
        );
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let pick_nan = k.m.cmp(k.b, pred::EQ, init_bits, k0);
        let pick_denorm = k.m.cmp(k.b, pred::EQ, init_bits, k1);
        let br_nan = k.m.new_block();
        let br_other = k.m.new_block();
        let br_denorm = k.m.new_block();
        let br_nzero = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(pick_nan, br_nan, br_other));
        k.m.terminate(br_other, Term::CondBr(pick_denorm, br_denorm, br_nzero));
        k.m.terminate(br_nan, Term::Br(head));
        k.m.terminate(br_denorm, Term::Br(head));
        k.m.terminate(br_nzero, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let f_phi = k.m.phi(head, i32t);
        let f_val = k.m.cast(head, Cast::Bitcast, f_phi, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let f_next = k.m.bin(head, Bin::Add, f_val, one_f);
        let f_next_i = k.m.cast(head, Cast::Bitcast, f_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(
            idx,
            vec![(k0, br_nan), (k0, br_denorm), (k0, br_nzero), (next_idx, head)],
        );
        k.m.set_phi(
            f_phi,
            vec![
                (k_nan, br_nan),
                (k_denorm, br_denorm),
                (k_nzero, br_nzero),
                (f_next_i, head),
            ],
        );

        let f_exit = k.m.cast(exit, Cast::Bitcast, f_phi, f32t);
        let f_exit_scaled = k.m.bin(exit, Bin::Add, f_exit, one_f);
        let f_exit_int = k.m.cast(exit, Cast::FpToSi, f_exit_scaled, i32t);
        let out_mix = k.m.bin(exit, Bin::Add, f_exit_int, idx);
        k.m.call(exit, k.writes, vec![k0, out_mix]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(idx_id) = idx else { unreachable!() };
        let V::Inst(f_phi_id) = f_phi else { unreachable!() };
        assert_eq!(k.m.insts[idx_id as usize].ty, i32t, "integer induction phi stays i32");
        assert_eq!(k.m.insts[f_phi_id as usize].ty, f32t, "float loop phi must retype to f32");
        let Op::Phi(inc) = &k.m.insts[f_phi_id as usize].op else {
            panic!()
        };
        let has_bits = |bits: u32| {
            inc.iter().any(|&(v, _)| match v {
                V::Const(c) => matches!(k.m.consts[c as usize].1, Const::Float(b) if b == bits),
                _ => false,
            })
        };
        assert!(has_bits(0x7fc0_0001), "qNaN payload bit pattern must be preserved");
        assert!(has_bits(0x0000_0001), "denormal bit pattern must be preserved");
        assert!(has_bits(0x8000_0000), "-0.0 bit pattern must be preserved");
        assert!(inc.iter().any(|&(v, _)| v == f_next), "backedge must take f_next directly");

        // 2. Real Shader container validated by dxil.dll.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([1, 1, 1]);
        s.user_data = 1;
        let ud = s.user_data_handle();
        let (e, si32, sf32) = (s.entry, s.t.i32, s.t.f32);
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.f32", vec![sf32; 4]);
        let (sk0, sk1, sk4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let seed_cb = s.op(e, "cbufferLoadLegacy.f32", Attr::ReadOnly, cbuf_ret, 59, &[ud, sk0]);
        let seed_f = s.m.extract(e, seed_cb, 0);
        let seed_f_i = s.m.cast(e, Cast::Bitcast, seed_f, si32);
        let head_b = s.m.new_block();
        let exit_b = s.m.new_block();
        s.m.terminate(e, Term::Br(head_b));
        let i_phi = s.m.phi(head_b, si32);
        let acc_i_phi = s.m.phi(head_b, si32);
        let acc_f = s.m.cast(head_b, Cast::Bitcast, acc_i_phi, sf32);
        let half_f = s.m.f32(0.5f32.to_bits());
        let acc_next_f = s.m.bin(head_b, Bin::Add, acc_f, half_f);
        let acc_next_i = s.m.cast(head_b, Cast::Bitcast, acc_next_f, si32);
        let i_next = s.m.bin(head_b, Bin::Add, i_phi, sk1);
        let cont = s.m.cmp(head_b, pred::IULT, i_next, sk4);
        s.m.terminate(head_b, Term::CondBr(cont, head_b, exit_b));
        s.m.set_phi(i_phi, vec![(sk0, e), (i_next, head_b)]);
        s.m.set_phi(acc_i_phi, vec![(seed_f_i, e), (acc_next_i, head_b)]);
        let final_f = s.m.cast(exit_b, Cast::Bitcast, acc_i_phi, sf32);
        let uav = s.heap_handle(exit_b, sk0, false, false, (11 | 0x1000, 0));
        let undef_f = s.m.undef(sf32);
        let undef = s.m.undef(si32);
        let mask1 = k_mask(&mut s.m);
        s.op(
            exit_b,
            "rawBufferStore.f32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, sk0, undef, final_f, undef_f, undef_f, undef_f, mask1, sk4],
        );
        s.m.terminate(exit_b, Term::Ret);

        let V::Inst(acc_phi_id) = acc_i_phi else { unreachable!() };
        s.m.optimise(ALL);
        assert_eq!(s.m.insts[acc_phi_id as usize].ty, sf32);
        let mut dxil = s.finish();
        #[cfg(windows)]
        if let Some(path) = crate::emit::validator::Validator::default_path() {
            let mut v = crate::emit::validator::Validator::load(Some(&path))
                .expect("Windows SDK dxil.dll validator should load");
            v.validate(&mut dxil).unwrap();
        }
    }

    fn k_mask(m: &mut Module) -> V {
        m.i8(1)
    }

    #[test]
    fn retype_float_phis_rejects_signaling_nan_bits() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k_snan, k_inf) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(0x7f80_0001),
            k.m.i32(0x7f80_0000),
        );
        let sel_in = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::EQ, sel_in, k0);
        let (br_a, br_b, head, exit) = (
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
            k.m.new_block(),
        );
        k.m.terminate(k.b, Term::CondBr(cond, br_a, br_b));
        k.m.terminate(br_a, Term::Br(head));
        k.m.terminate(br_b, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let snan_phi = k.m.phi(head, i32t);
        let inf_phi = k.m.phi(head, i32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let snan_f = k.m.cast(head, Cast::Bitcast, snan_phi, f32t);
        let snan_next = k.m.bin(head, Bin::Add, snan_f, one_f);
        let snan_next_i = k.m.cast(head, Cast::Bitcast, snan_next, i32t);
        let inf_f = k.m.cast(head, Cast::Bitcast, inf_phi, f32t);
        let inf_next = k.m.bin(head, Bin::Add, inf_f, one_f);
        let inf_next_i = k.m.cast(head, Cast::Bitcast, inf_next, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, br_a), (k0, br_b), (next_idx, head)]);
        k.m.set_phi(
            snan_phi,
            vec![(k_snan, br_a), (k_inf, br_b), (snan_next_i, head)],
        );
        k.m.set_phi(
            inf_phi,
            vec![(k_inf, br_a), (k_inf, br_b), (inf_next_i, head)],
        );

        let snan_out = k.m.cast(exit, Cast::Bitcast, snan_phi, f32t);
        let inf_out = k.m.cast(exit, Cast::Bitcast, inf_phi, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, snan_out, inf_out);
        let sum_i = k.m.cast(exit, Cast::FpToUi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let V::Inst(snan_id) = snan_phi else { unreachable!() };
        let V::Inst(inf_id) = inf_phi else { unreachable!() };
        assert_eq!(k.m.insts[snan_id as usize].ty, i32t, "sNaN incoming phi must remain i32");
        assert_eq!(k.m.insts[inf_id as usize].ty, f32t, "Inf incoming phi may retype to f32");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_prunes_candidates_feeding_unretyped_cyclic_i32_phi() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let init_bits = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_f = k.m.cast(k.b, Cast::Bitcast, init_bits, f32t);
        let init_i = k.m.cast(k.b, Cast::Bitcast, init_f, i32t);

        let loop1 = k.m.new_block();
        let loop2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(loop1));

        let idx = k.m.phi(loop1, i32t);
        let p = k.m.phi(loop1, i32t);
        let s = k.m.phi(loop1, i32t);
        let p_f = k.m.cast(loop1, Cast::Bitcast, p, f32t);
        let one_f = k.m.f32(1.0f32.to_bits());
        let p_next_f = k.m.bin(loop1, Bin::Add, p_f, one_f);
        let p_next_i = k.m.cast(loop1, Cast::Bitcast, p_next_f, i32t);
        let next_idx = k.m.bin(loop1, Bin::Add, idx, k1);
        let more1 = k.m.cmp(loop1, pred::IULT, next_idx, k1);
        k.m.terminate(loop1, Term::CondBr(more1, loop1, loop2));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, loop1)]);
        k.m.set_phi(p, vec![(init_i, k.b), (p_next_i, loop1)]);
        k.m.set_phi(s, vec![(init_i, k.b), (p, loop1)]);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // `p` feeds `q`, and `s` consumes `p`; both must be pruned so no dangling `f32`
        // edge enters `q` and no unresolved `s` input remains.
        let q = k.m.phi(loop2, i32t);
        let more2 = k.m.cmp(loop2, pred::IULT, init_bits, k1);
        k.m.set_phi(q, vec![(p, loop1), (q, loop2)]);
        k.m.terminate(loop2, Term::CondBr(more2, loop2, exit));

        let p_out = k.m.cast(exit, Cast::Bitcast, p, f32t);
        let s_out = k.m.cast(exit, Cast::Bitcast, s, f32t);
        let sum_f = k.m.bin(exit, Bin::Add, p_out, s_out);
        let sum_i = k.m.cast(exit, Cast::FpToSi, sum_f, i32t);
        k.m.call(exit, k.writes, vec![k0, sum_i]);
        k.m.terminate(exit, Term::Ret);

        // Cyclic `i32` consumer PHI `q` never reaches a bitcast user, so it stays `i32`.
        // Component-isolated retyping converts float PHIs `p` and `s` to `f32` while
        // emitting a clean boundary `bitcast f32 -> i32` at the head of `loop1` for `q`.
        assert!(k.m.retype_float_phis());
        for (phi_v, expected_ty) in [(p, f32t), (s, f32t), (q, i32t)] {
            let V::Inst(id) = phi_v else { unreachable!() };
            let phi_ty = k.m.insts[id as usize].ty;
            assert_eq!(phi_ty, expected_ty, "PHI {id} type mismatch");
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            for &(v, _) in inc {
                assert_eq!(
                    k.m.type_of(v),
                    phi_ty,
                    "PHI {id} incoming {v:?} must match PHI type"
                );
            }
        }
        assert!(!k.m.retype_float_phis(), "second retype call must be idempotent");
        k.m.write();
    }

    #[test]
    fn retype_float_phis_rejects_negative_and_max_payload_snan() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, one_f) = (k.m.i32(0), k.m.i32(1), k.m.f32(1.0f32.to_bits()));
        let (k_nsnan, k_msnan, k_qnan, k_ninf, k_ndenorm) = (
            k.m.i32(0xff80_0001),
            k.m.i32(0x7fbf_ffff),
            k.m.i32(0xffc0_0001),
            k.m.i32(0xff80_0000),
            k.m.i32(0x8000_0001),
        );
        let sel = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c1 = k.m.cmp(k.b, pred::EQ, sel, k0);
        let b1 = k.m.new_block();
        let b2 = k.m.new_block();
        let head = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(c1, b1, b2));
        k.m.terminate(b1, Term::Br(head));
        k.m.terminate(b2, Term::Br(head));

        let idx = k.m.phi(head, i32t);
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, k1);
        k.m.set_phi(idx, vec![(k0, b1), (k0, b2), (next_idx, head)]);

        let make_loop_phi = |m: &mut Module, init_a: V, init_b: V| {
            let p = m.phi(head, i32t);
            let pf = m.cast(head, Cast::Bitcast, p, f32t);
            let next_f = m.bin(head, Bin::Add, pf, one_f);
            let next_i = m.cast(head, Cast::Bitcast, next_f, i32t);
            m.set_phi(p, vec![(init_a, b1), (init_b, b2), (next_i, head)]);
            (p, m.cast(exit, Cast::Bitcast, p, f32t))
        };

        let (p_nsnan, u_nsnan) = make_loop_phi(&mut k.m, k_nsnan, k_ninf);
        let (p_msnan, u_msnan) = make_loop_phi(&mut k.m, k_msnan, k_ninf);
        let (p_ok, u_ok) = make_loop_phi(&mut k.m, k_qnan, k_ninf);
        let (p_nd, u_nd) = make_loop_phi(&mut k.m, k_ndenorm, k_qnan);
        k.m.terminate(head, Term::CondBr(more, head, exit));

        let s1 = k.m.bin(exit, Bin::Add, u_nsnan, u_msnan);
        let s2 = k.m.bin(exit, Bin::Add, u_ok, u_nd);
        let sum = k.m.bin(exit, Bin::Add, s1, s2);
        let out_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
        k.m.call(exit, k.writes, vec![k0, out_i]);
        k.m.terminate(exit, Term::Ret);

        assert!(k.m.retype_float_phis());
        let ty_of = |v: V| -> Ty { k.m.type_of(v) };
        assert_eq!(ty_of(p_nsnan), i32t, "negative sNaN 0xff80_0001 must stay i32");
        assert_eq!(ty_of(p_msnan), i32t, "max-payload sNaN 0x7fbf_ffff must stay i32");
        assert_eq!(ty_of(p_ok), f32t, "0xffc0_0001 / 0xff80_0000 must retype to f32");
        assert_eq!(ty_of(p_nd), f32t, "0x8000_0001 / 0xffc0_0001 must retype to f32");

        let float_bits_in_phi = |phi: V| -> Vec<u32> {
            let V::Inst(id) = phi else { unreachable!() };
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            inc.iter()
                .filter_map(|&(v, _)| match v {
                    V::Const(c) => match k.m.consts[c as usize].1 {
                        Const::Float(b) => Some(b),
                        _ => None,
                    },
                    _ => None,
                })
                .collect()
        };
        assert_eq!(float_bits_in_phi(p_ok), vec![0xffc0_0001, 0xff80_0000]);
        assert_eq!(float_bits_in_phi(p_nd), vec![0x8000_0001, 0xffc0_0001]);
        k.m.write();
    }

    #[test]
    fn retype_float_phis_swapped_header_phis() {
        let mut results: Vec<[bool; 2]> = Vec::new();
        for p_first in [true, false] {
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let ra = k.m.call(k.b, k.reads, vec![k0, k0]);
            let rb = k.m.call(k.b, k.reads, vec![k0, k1]);
            let fa = k.m.cast(k.b, Cast::SiToFp, ra, f32t);
            let fb = k.m.cast(k.b, Cast::SiToFp, rb, f32t);
            let ba = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
            let bb = k.m.cast(k.b, Cast::Bitcast, fb, i32t);
            let l = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(k.b, Term::Br(l));

            let (p, q) = if p_first {
                (k.m.phi(l, i32t), k.m.phi(l, i32t))
            } else {
                let q = k.m.phi(l, i32t);
                let p = k.m.phi(l, i32t);
                (p, q)
            };
            k.m.set_phi(p, vec![(ba, k.b), (q, l)]);
            k.m.set_phi(q, vec![(bb, k.b), (p, l)]);
            let pf = k.m.cast(l, Cast::Bitcast, p, f32t);
            let qf = k.m.cast(l, Cast::Bitcast, q, f32t);
            let cnt = k.m.call(l, k.reads, vec![k1, k0]);
            let cont = k.m.cmp(l, pred::NE, cnt, k0);
            k.m.terminate(l, Term::CondBr(cont, l, exit));
            let sum = k.m.bin(exit, Bin::Add, pf, qf);
            let sum_i = k.m.cast(exit, Cast::Bitcast, sum, i32t);
            k.m.call(exit, k.writes, vec![k0, sum_i]);
            k.m.terminate(exit, Term::Ret);

            assert!(k.m.retype_float_phis());
            for phi in [p, q] {
                let V::Inst(id) = phi else { unreachable!() };
                assert_eq!(k.m.insts[id as usize].ty, f32t);
                let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                    panic!()
                };
                for &(v, _) in inc {
                    assert_eq!(k.m.type_of(v), f32t);
                }
            }
            k.m.write();
            results.push([k.m.type_of(p) == f32t, k.m.type_of(q) == f32t]);
        }
        assert_eq!(results[0], [true, true]);
        assert_eq!(results[0], results[1]);
    }

    #[test]
    fn retype_float_phis_duplicate_pred_entries_stay_identical() {
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k_const, k_undef) = (k.m.i32(0), k.m.i32(0x3f80_0000), k.m.undef(i32t));
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, h, h));

        let p_const = k.m.phi(h, i32t);
        let p_undef = k.m.phi(h, i32t);
        k.m.set_phi(p_const, vec![(k_const, k.b), (k_const, k.b)]);
        k.m.set_phi(p_undef, vec![(k_undef, k.b), (k_undef, k.b)]);
        let f1 = k.m.cast(h, Cast::Bitcast, p_const, f32t);
        let f2 = k.m.cast(h, Cast::Bitcast, p_undef, f32t);
        let sum = k.m.bin(h, Bin::Add, f1, f2);
        let sum_i = k.m.cast(h, Cast::Bitcast, sum, i32t);
        k.m.call(h, k.writes, vec![k0, sum_i]);
        k.m.terminate(h, Term::Ret);

        assert!(k.m.retype_float_phis());
        for phi in [p_const, p_undef] {
            let V::Inst(id) = phi else { unreachable!() };
            assert_eq!(k.m.insts[id as usize].ty, f32t);
            let Op::Phi(inc) = &k.m.insts[id as usize].op else {
                panic!()
            };
            assert_eq!(inc.len(), 2);
            assert_eq!(inc[0], inc[1], "duplicate pred entries must stay identical V");
        }
        k.m.write();
    }

    #[test]
    fn retype_float_phis_idempotent_and_no_f32_type() {
        // 1. i32-only module (no float type registered) returns false cleanly.
        let mut k = kit();
        let i32t = k.m.int(32);
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let h = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let p = k.m.phi(h, i32t);
        k.m.set_phi(p, vec![(r, k.b)]);
        k.m.call(h, k.writes, vec![k0, p]);
        k.m.terminate(h, Term::Ret);
        assert!(!k.m.retype_float_phis());
        k.m.write();

        // 2. Second call after retype returns false.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, kf) = (k2.m.i32(0), k2.m.f32(1.0f32.to_bits()));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let rf = k2.m.cast(k2.b, Cast::SiToFp, r, f32t);
        let rbi = k2.m.cast(k2.b, Cast::Bitcast, rf, i32t);
        let br_f = k2.m.cmp(k2.b, pred::NE, r, k0);
        let (b1, b2, j) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(br_f, b1, b2));
        k2.m.terminate(b1, Term::Br(j));
        k2.m.terminate(b2, Term::Br(j));
        let phi = k2.m.phi(j, i32t);
        let one_bits = k2.m.i32(0x3f80_0000);
        k2.m.set_phi(phi, vec![(rbi, b1), (one_bits, b2)]);
        let used = k2.m.cast(j, Cast::Bitcast, phi, f32t);
        let sum = k2.m.bin(j, Bin::Add, used, kf);
        let sum_i = k2.m.cast(j, Cast::Bitcast, sum, i32t);
        k2.m.call(j, k2.writes, vec![k0, sum_i]);
        k2.m.terminate(j, Term::Ret);
        assert!(k2.m.retype_float_phis());
        assert!(!k2.m.retype_float_phis(), "second retype call must return false");
        k2.m.write();
    }

    #[test]
    fn bitcast_select_fold() {
        // 1. Fold `bitcast(select(c, bc(fa), undef_i)) -> select(c, fa, undef_f)`.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let k0 = k.m.i32(0);
        let r = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::NE, r, k0);
        let fa = k.m.cast(k.b, Cast::SiToFp, r, f32t);
        let bc_fa = k.m.cast(k.b, Cast::Bitcast, fa, i32t);
        let undef_i = k.m.undef(i32t);
        let sel = k.m.select(k.b, cond, bc_fa, undef_i);
        let bc_sel = k.m.cast(k.b, Cast::Bitcast, sel, f32t);
        let out_i = k.m.cast(k.b, Cast::FpToSi, bc_sel, i32t);
        k.m.call(k.b, k.writes, vec![k0, out_i]);
        k.m.terminate(k.b, Term::Ret);

        let V::Inst(sel_id) = bc_sel else { unreachable!() };
        k.m.optimise(FOLD | DEAD);
        assert!(matches!(
            k.m.insts[sel_id as usize].op,
            Op::Select(c, a, b) if c == cond && a == fa && matches!(b, V::Const(ci) if k.m.consts[ci as usize] == (f32t, Const::Undef))
        ));
        k.m.write();

        // 2. sNaN on second arm must refuse the fold WITHOUT leaking constants into `m.consts` from the first arm.
        let mut k2 = kit();
        let (i32t, f32t) = (k2.m.int(32), k2.m.float());
        let (k0, k_one_bits, k_snan) = (k2.m.i32(0), k2.m.i32(0x3f80_0000), k2.m.i32(0x7f80_0001));
        let r = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let cond = k2.m.cmp(k2.b, pred::NE, r, k0);
        let sel = k2.m.select(k2.b, cond, k_one_bits, k_snan);
        let bc_sel = k2.m.cast(k2.b, Cast::Bitcast, sel, f32t);
        let out_i = k2.m.cast(k2.b, Cast::FpToSi, bc_sel, i32t);
        k2.m.call(k2.b, k2.writes, vec![k0, out_i]);
        k2.m.terminate(k2.b, Term::Ret);

        let consts_before = k2.m.consts.len();
        let mut changed = false;
        let V::Inst(bc_id) = bc_sel else { unreachable!() };
        assert_eq!(k2.m.simplify(bc_id, &mut changed), None);
        assert!(!changed, "sNaN second arm must not fold");
        assert_eq!(
            k2.m.consts.len(),
            consts_before,
            "failed select-bitcast fold must not leak first-arm f32 constant"
        );
    }

    #[test]
    fn umin_folding_and_blackwell_hang_guard_safety() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let umin_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(umin_ty);
        let umin_fn = k.m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let op40 = k.m.i32(40);
        let k0 = k.m.i32(0);
        let k1 = k.m.i32(1);
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);

        let umin = |m: &mut Module, a: V, b: V| m.call(k.b, umin_fn, vec![op40, a, b]);

        // 1. UMin(const_a, const_b) -> min(a, b)
        let k500 = k.m.i32(500);
        let k100 = k.m.i32(100);
        let c_fold = umin(&mut k.m, k500, k100);

        // 2. UMin(UMin(x, 606782), 999999) -> UMin(x, 606782)
        let k606 = k.m.i32(606_782);
        let k999 = k.m.i32(999_999);
        let u1 = umin(&mut k.m, x, k606);
        let u1_outer = umin(&mut k.m, u1, k999);

        // 3. UMin(UMin(y, 999999), 606782) -> UMin(y, 606782) (inner dropped)
        let u2 = umin(&mut k.m, y, k999);
        let u2_outer = umin(&mut k.m, u2, k606);

        // 4. Provably in-range t252 offset: UMin((x >> 5) << 2, 0x7fffffc0) -> (x >> 5) << 2
        let guard = k.m.i32(0x7fff_ffc0);
        let k5 = k.m.i32(5);
        let k2 = k.m.i32(2);
        let sh5 = k.m.bin(k.b, Bin::LShr, x, k5);
        let t252_byte = k.m.bin(k.b, Bin::Shl, sh5, k2);
        let t252_clamped = umin(&mut k.m, t252_byte, guard);

        // 5. Provably in-range t253 offset: UMin(UMin(x, 2097151) << 2, 0x7fffffc0) -> UMin(x, 2097151) << 2
        let k2m = k.m.i32(2_097_151);
        let slot = umin(&mut k.m, x, k2m);
        let t253_byte = k.m.bin(k.b, Bin::Shl, slot, k2);
        let t253_clamped = umin(&mut k.m, t253_byte, guard);

        // 6. ZExt(i1) and Select of masked values <= guard
        let cmp = k.m.cmp(k.b, pred::NE, x, k0);
        let zx = k.m.cast(k.b, Cast::ZExt, cmp, i32t);
        let k32 = k.m.i32(32);
        let zx_clamped = umin(&mut k.m, zx, k32);

        // 7. NEGATIVE / BLACKWELL HANG-GUARD TESTS: MUST NOT BE REMOVED!
        let k4 = k.m.i32(4);
        // 7a. Unproven dynamic x
        let keep_dyn = umin(&mut k.m, x, guard);
        // 7b. `in_heap` `entry << 4` (unbounded shift)
        let sh4 = k.m.bin(k.b, Bin::Shl, x, k4);
        let keep_sh4 = umin(&mut k.m, sh4, guard);
        // 7c. `(x & 0x07FF_FFFF) << 4`: max is 0x7FFF_FFF0 > 0x7FFF_FFC0!
        let m27 = k.m.i32(0x07ff_ffff);
        let masked27 = k.m.bin(k.b, Bin::And, x, m27);
        let sh4_27 = k.m.bin(k.b, Bin::Shl, masked27, k4);
        let keep_27 = umin(&mut k.m, sh4_27, guard);
        // 7d. `x + 4` (can wrap past 2^32!)
        let add4 = k.m.bin(k.b, Bin::Add, x, k4);
        let keep_add4 = umin(&mut k.m, add4, guard);

        // Keep all results live via writes.
        let mut sink = c_fold;
        for v in [
            u1_outer,
            u2_outer,
            t252_clamped,
            t253_clamped,
            zx_clamped,
            keep_dyn,
            keep_sh4,
            keep_27,
            keep_add4,
        ] {
            sink = k.m.bin(k.b, Bin::Add, sink, v);
        }
        k.m.call(k.b, k.writes, vec![k0, sink]);
        k.m.terminate(k.b, Term::Ret);

        k.m.optimise(FOLD | REUSE | DEAD);

        // Count remaining UMin calls:
        // Kept: u1 (x, 606782), u2_outer (y, 606782), slot (x, 2097151),
        //       keep_dyn, keep_sh4, keep_27, keep_add4 = 7 UMin calls total!
        // Folded away: c_fold, u1_outer, u2 (inner), t252_clamped, t253_clamped, zx_clamped = 6 removed!
        let umin_calls: Vec<(V, V)> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&id| match &k.m.insts[id as usize].op {
                Op::Call(f, args) => k.m.umin_args(*f, args),
                _ => None,
            })
            .collect();
        assert_eq!(
            umin_calls.len(),
            7,
            "expected exactly 7 remaining UMin calls (3 inner clamps + 4 hang guards), got {umin_calls:?}"
        );
        // Confirm all 4 Blackwell 0x7fffffc0 hang guards on unproven offsets survived!
        let guard_calls = umin_calls
            .iter()
            .filter(|&&(_, b)| k.m.int_k(b) == Some((32, 0x7fff_ffc0)))
            .count();
        assert_eq!(
            guard_calls, 4,
            "all 4 unproven 0x7fffffc0 hang guards must be preserved, got {umin_calls:?}"
        );
        // Confirm no 999_999 clamp survived.
        assert!(
            !umin_calls
                .iter()
                .any(|&(_, b)| k.m.int_k(b) == Some((32, 999_999))),
            "outer redundant 999999 clamp must be folded away"
        );
        k.m.write();
    }

    #[test]
    fn s1b_slot_memory_fixed_cse_across_store() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let slot_mem = m.i32(u32::from(SLOT_MEMORY));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let bind_mem = m.aggregate(bind_ty, &[slot_mem, slot_mem, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);

        let h_mem_raw = m.call(b, f_bind, vec![op_bind, bind_mem, slot_mem, b_false]);
        let h_mem = m.call(b, f_ann, vec![op_ann, h_mem_raw, props]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props]);

        let r1 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v1 = m.extract(b, r1, 0);
        m.call(b, f_store, vec![op_store, h_uav, c0, undef, v1, v1, v1, v1, mask15, c4]);
        let r2 = m.call(b, f_load, vec![op_load, h_mem, c0, undef, mask15, c4]);
        let v2 = m.extract(b, r2, 0);
        let sum = m.bin(b, Bin::Add, v1, v2);
        m.call(b, f_store, vec![op_store, h_uav, c4, undef, sum, sum, sum, sum, mask15, c4]);
        m.terminate(b, Term::Ret);

        m.optimise(FIXED | REUSE | DEAD);
        let mem_loads = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"))
            .count();
        assert_eq!(mem_loads, 1, "SLOT_MEMORY (t254) loads must CSE across buffer stores under FIXED");
        m.write();
    }

    #[test]
    fn s2_select_i1_collapse_algebra_and_learn_select() {
        // 1. select i1 collapse, CondBr inversion, xor/and/or identities, pow2 udiv/urem.
        let mut k = kit();
        let i1t = k.m.int(1);
        let (k0, k1, k2, k8, k16) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(8), k.m.i32(16));
        let (bt, bf, bu) = (k.m.bool(true), k.m.bool(false), k.m.undef(i1t));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let z = k.m.call(k.b, k.reads, vec![k1, k0]);
        let c = k.m.cmp(k.b, pred::NE, x, k0);
        let t = k.m.cmp(k.b, pred::NE, y, k0);
        let f = k.m.cmp(k.b, pred::NE, z, k0);

        let s_not = k.m.select(k.b, c, bf, bt);
        let s_and = k.m.select(k.b, c, t, bf);
        let s_or = k.m.select(k.b, c, bt, f);
        let s_undef = k.m.select(k.b, c, bu, bf);
        let s_inv = k.m.select(k.b, s_not, x, y);
        let x_dbl = k.m.bin(k.b, Bin::Xor, s_not, bt);
        let a_abs = k.m.bin(k.b, Bin::And, c, s_and);
        let a_comp = k.m.bin(k.b, Bin::And, c, s_not);
        let udiv8 = k.m.bin(k.b, Bin::UDiv, x, k8);
        let urem16 = k.m.bin(k.b, Bin::URem, x, k16);

        let pick_dbl = k.m.select(k.b, x_dbl, k1, k0);
        let pick_abs = k.m.select(k.b, a_abs, k1, k0);
        let pick_comp = k.m.select(k.b, a_comp, k1, k2);
        let pick_or = k.m.select(k.b, s_or, k1, k0);
        let pick_undef = k.m.select(k.b, s_undef, k1, k0);
        k.m.call(k.b, k.writes, vec![s_inv, udiv8]);
        k.m.call(k.b, k.writes, vec![urem16, pick_dbl]);
        k.m.call(k.b, k.writes, vec![pick_abs, pick_comp]);
        k.m.call(k.b, k.writes, vec![pick_or, pick_undef]);

        let b_then = k.m.new_block();
        let b_else = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(s_not, b_then, b_else));
        k.m.call(b_then, k.writes, vec![k1, k0]);
        k.m.terminate(b_then, Term::Ret);
        k.m.call(b_else, k.writes, vec![k2, k0]);
        k.m.terminate(b_else, Term::Ret);

        k.m.optimise(FOLD | REUSE | FACTS | DEAD);

        let inst_op = |v: V| -> &Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &k.m.insts[id as usize].op
        };
        assert!(matches!(inst_op(s_and), Op::Bin(Bin::And, a, b) if *a == c && *b == t));
        assert!(matches!(inst_op(s_or), Op::Bin(Bin::Or, a, b) if *a == c && *b == f));
        assert!(
            matches!(inst_op(s_undef), Op::Select(cond, a, b) if *cond == c && *a == bu && *b == bf),
            "select(c, undef, false) must NOT be rewritten to and"
        );
        assert!(
            matches!(inst_op(s_inv), Op::Select(cond, a, b) if *cond == c && *a == y && *b == x),
            "select(xor(c, true), x, y) must invert to select(c, y, x)"
        );
        assert!(
            matches!(inst_op(udiv8), Op::Bin(Bin::LShr, a, s) if *a == x && k.m.int_k(*s) == Some((32, 3))),
            "udiv by 8 must fold to lshr by 3"
        );
        assert!(
            matches!(inst_op(urem16), Op::Bin(Bin::And, a, m) if *a == x && k.m.int_k(*m) == Some((32, 15))),
            "urem by 16 must fold to and with 15"
        );
        assert!(
            matches!(inst_op(pick_dbl), Op::Select(cond, ..) if *cond == c),
            "xor(xor(c, true), true) must collapse to c"
        );
        assert!(
            matches!(inst_op(pick_abs), Op::Select(cond, ..) if *cond == s_and),
            "and(c, and(c, t)) must collapse to inner and"
        );
        assert_eq!(stores(&k.m, k.b)[2][1], k2, "and(c, xor(c, true)) must fold to false -> k2");
        assert!(
            matches!(k.m.blocks[k.b].term, Some(Term::CondBr(cond, a, b)) if cond == c && a == b_else && b == b_then),
            "CondBr(xor(c, true), t, f) must invert to CondBr(c, f, t)"
        );
        k.m.write();

        // 2. learn(Op::Select) with FACTS only (no FOLD rewriting Select -> And/Or).
        let mut k2_kit = kit();
        let (z0, z1, z2) = (k2_kit.m.i32(0), k2_kit.m.i32(1), k2_kit.m.i32(2));
        let (y_true, y_false) = (k2_kit.m.bool(true), k2_kit.m.bool(false));
        let a = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z0]);
        let b_val = k2_kit.m.call(k2_kit.b, k2_kit.reads, vec![z0, z1]);
        let c1 = k2_kit.m.cmp(k2_kit.b, pred::NE, a, z0);
        let t1 = k2_kit.m.cmp(k2_kit.b, pred::NE, b_val, z0);
        // select(c1, t1, false): holds == true forces c1 = true and t1 = true;
        // holds == false forces NEITHER.
        let sel_and = k2_kit.m.select(k2_kit.b, c1, t1, y_false);
        let b_true = k2_kit.m.new_block();
        let b_false = k2_kit.m.new_block();
        k2_kit.m.terminate(k2_kit.b, Term::CondBr(sel_and, b_true, b_false));

        let use_c_in_true = k2_kit.m.select(b_true, c1, z1, z0);
        let use_t_in_true = k2_kit.m.select(b_true, t1, z2, z0);
        k2_kit.m.call(b_true, k2_kit.writes, vec![use_c_in_true, use_t_in_true]);
        k2_kit.m.terminate(b_true, Term::Ret);

        let use_c_in_false = k2_kit.m.select(b_false, c1, z1, z0);
        // Also test holds == false on select(c1, true, t1) -> forces c1 = false and t1 = false.
        let sel_or = k2_kit.m.select(b_false, c1, y_true, t1);
        let b_or_t = k2_kit.m.new_block();
        let b_or_f = k2_kit.m.new_block();
        k2_kit.m.call(b_false, k2_kit.writes, vec![use_c_in_false, z0]);
        k2_kit.m.terminate(b_false, Term::CondBr(sel_or, b_or_t, b_or_f));

        let use_c_or_t = k2_kit.m.select(b_or_t, c1, z1, z0);
        k2_kit.m.call(b_or_t, k2_kit.writes, vec![use_c_or_t, z1]);
        k2_kit.m.terminate(b_or_t, Term::Ret);

        let use_c_or_f = k2_kit.m.select(b_or_f, c1, z1, z0);
        let use_t_or_f = k2_kit.m.select(b_or_f, t1, z2, z0);
        k2_kit.m.call(b_or_f, k2_kit.writes, vec![use_c_or_f, use_t_or_f]);
        k2_kit.m.terminate(b_or_f, Term::Ret);

        k2_kit.m.optimise(FACTS | DEAD);
        let sel_cond = |v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match k2_kit.m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(use_c_in_true), y_true, "select(c, t, false)==true learns c=true");
        assert_eq!(sel_cond(use_t_in_true), y_true, "select(c, t, false)==true learns t=true");
        assert_eq!(sel_cond(use_c_in_false), c1, "select(c, t, false)==false must not learn c");
        assert_eq!(sel_cond(use_c_or_t), c1, "select(c, true, t)==true must not learn c");
        assert_eq!(sel_cond(use_c_or_f), y_false, "select(c, true, t)==false learns c=false");
        assert_eq!(sel_cond(use_t_or_f), y_false, "select(c, true, t)==false learns t=false");
        k2_kit.m.write();
    }

    #[test]
    fn s4_threads_single_pred_phi_trampoline_and_preserves_invariants() {
        // 1. Safe 1-pred empty trampoline into PHI join threads and rewrites PHI incoming block.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let other = k.m.new_block();
        let join = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, other));
        k.m.terminate(e, Term::Br(join));
        k.m.call(other, k.writes, vec![y, k1]);
        k.m.terminate(other, Term::Br(join));
        let phi = k.m.phi(join, i32t);
        k.m.set_phi(phi, vec![(x, e), (y, other)]);
        k.m.call(join, k.writes, vec![phi, k0]);
        k.m.terminate(join, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e], "safe 1-pred empty trampoline e into PHI block must thread");
        assert!(reached[k.b] && reached[other] && reached[join]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == join && b == other));
        let Op::Phi(inc) = &k.m.insts[match phi {
            V::Inst(id) => id as usize,
            _ => unreachable!(),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(x, k.b), (y, other)]);
        k.m.write();

        // 2. Double trampoline `p -> (e1, e2) -> join` threads at most ONE arm so `p` is not duplicated.
        let mut k2 = kit();
        let i32t = k2.m.int(32);
        let (k0, k1) = (k2.m.i32(0), k2.m.i32(1));
        let x = k2.m.call(k2.b, k2.reads, vec![k0, k0]);
        let y = k2.m.call(k2.b, k2.reads, vec![k0, k1]);
        let cond = k2.m.cmp(k2.b, pred::IULT, x, y);
        let (e1, e2, join) = (k2.m.new_block(), k2.m.new_block(), k2.m.new_block());
        k2.m.terminate(k2.b, Term::CondBr(cond, e1, e2));
        k2.m.terminate(e1, Term::Br(join));
        k2.m.terminate(e2, Term::Br(join));
        let phi = k2.m.phi(join, i32t);
        k2.m.set_phi(phi, vec![(x, e1), (y, e2)]);
        k2.m.call(join, k2.writes, vec![phi, k0]);
        k2.m.terminate(join, Term::Ret);

        k2.m.optimise(ALL);
        let r2 = k2.m.reached();
        assert_eq!(
            usize::from(r2[e1]) + usize::from(r2[e2]),
            1,
            "exactly one of the two trampolines must survive to avoid duplicate pred in PHI"
        );
        k2.m.write();

        // 3. Dedicated loop exit into a multi-pred PHI target MUST NOT be threaded.
        let mut k3 = kit();
        let i32t = k3.m.int(32);
        let (k0, k1, k4) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(4));
        let init_v = k3.m.call(k3.b, k3.reads, vec![k0, k0]);
        let init_c = k3.m.cmp(k3.b, pred::IULT, init_v, k4);
        let h = k3.m.new_block();
        let exit_edge = k3.m.new_block();
        let other_arm = k3.m.new_block();
        let multi_exit = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(init_c, h, other_arm));
        let iv = k3.m.phi(h, i32t);
        let next = k3.m.bin(h, Bin::Add, iv, k1);
        let cont = k3.m.cmp(h, pred::IULT, next, k4);
        k3.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k3.m.set_phi(iv, vec![(k0, k3.b), (next, h)]);
        k3.m.terminate(exit_edge, Term::Br(multi_exit));
        k3.m.call(other_arm, k3.writes, vec![init_v, k1]);
        k3.m.terminate(other_arm, Term::Br(multi_exit));
        let exit_phi = k3.m.phi(multi_exit, i32t);
        k3.m.set_phi(exit_phi, vec![(next, exit_edge), (init_v, other_arm)]);
        k3.m.call(multi_exit, k3.writes, vec![exit_phi, k0]);
        k3.m.terminate(multi_exit, Term::Ret);

        k3.m.optimise(ALL);
        let r3 = k3.m.reached();
        assert!(r3[exit_edge], "dedicated loop exit into multi-pred PHI block must be preserved");
        assert!(matches!(k3.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k3.m.write();
    }

    #[test]
    fn known_u32_max_and_f32_finiteness_bounds() {
        let mut k = kit();
        let (i1t, i8t, i32t, f32t) = (k.m.int(1), k.m.int(8), k.m.int(32), k.m.float());
        let (k0, k1, k2, k4, k5) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(4), k.m.i32(5));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        // DXIL intrinsic helpers for known_u32_max.
        let bin_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(bin_i32_ty);
        let bin_i32 = k.m.function("dx.op.binary.i32", bin_i32_ty, Some(Attr::ReadNone), false);
        let unary_bits_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(unary_bits_ty);
        let unary_bits =
            k.m.function("dx.op.unaryBits.i32", unary_bits_ty, Some(Attr::ReadNone), false);
        let id0_ty = k.m.func_ty(i32t, vec![i32t]);
        k.m.ptr(id0_ty);
        let flat_tid = k.m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            id0_ty,
            Some(Attr::ReadNone),
            false,
        );
        let lane_fn = k.m.function("dx.op.waveGetLaneIndex", id0_ty, Some(Attr::ReadOnly), false);
        let tid_ty = k.m.func_ty(i32t, vec![i32t, i32t]);
        k.m.ptr(tid_ty);
        let tid_fn = k.m.function("dx.op.threadIdInGroup.i32", tid_ty, Some(Attr::ReadNone), false);

        let op96 = k.m.i32(96);
        let op95 = k.m.i32(95);
        let op111 = k.m.i32(111);
        let op31 = k.m.i32(31);
        let op32 = k.m.i32(32);
        let op39 = k.m.i32(39);
        let op40 = k.m.i32(40);
        let bt = k.m.bool(true);

        let v_flat = k.m.call(k.b, flat_tid, vec![op96]);
        let v_tid = k.m.call(k.b, tid_fn, vec![op95, k0]);
        let v_lane = k.m.call(k.b, lane_fn, vec![op111]);
        let v_cnt = k.m.call(k.b, unary_bits, vec![op31, x]);
        let v_fblo = k.m.call(k.b, unary_bits, vec![op32, x]);
        let v_umax = k.m.call(k.b, bin_i32, vec![op39, v_lane, v_cnt]);
        let v_umin = k.m.call(k.b, bin_i32, vec![op40, x, k4]);
        let v_or44 = k.m.bin(k.b, Bin::Or, v_umin, v_umin);
        let v_lshr_dyn = k.m.bin(k.b, Bin::LShr, v_lane, x);
        let v_mul_ok = k.m.bin(k.b, Bin::Mul, v_flat, k4);
        let v_mul_ovf = k.m.bin(k.b, Bin::Mul, x, k4);
        let v_zext_i1 = k.m.cast(k.b, Cast::ZExt, cond, i32t);
        let v_i8_k = k.m.i8(255);
        let v_zext_i8 = k.m.cast(k.b, Cast::ZExt, v_i8_k, i32t);
        let v_urem = k.m.bin(k.b, Bin::URem, x, k5);
        let v_udiv = k.m.bin(k.b, Bin::UDiv, v_flat, k2);
        let v_add_ok = k.m.bin(k.b, Bin::Add, v_lane, v_cnt);

        assert_eq!(k.m.known_u32_max(bt, 8), 1);
        assert_eq!(k.m.known_u32_max(v_i8_k, 8), 255);
        assert_eq!(k.m.known_u32_max(v_zext_i1, 8), 1);
        assert_eq!(k.m.known_u32_max(v_zext_i8, 8), 255);
        assert_eq!(k.m.known_u32_max(v_flat, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_tid, 8), 1023);
        assert_eq!(k.m.known_u32_max(v_lane, 8), 127);
        assert_eq!(k.m.known_u32_max(v_cnt, 8), 32);
        assert_eq!(k.m.known_u32_max(v_fblo, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_umax, 8), 127);
        assert_eq!(k.m.known_u32_max(v_umin, 8), 4);
        // Critical soundness check: max(a)=4, max(b)=4 -> a|b can be 3|4 = 7, NOT 4!
        assert_eq!(k.m.known_u32_max(v_or44, 8), 7);
        assert_eq!(k.m.known_u32_max(v_lshr_dyn, 8), 127);
        assert_eq!(k.m.known_u32_max(v_mul_ok, 8), 1023 * 4);
        assert_eq!(k.m.known_u32_max(v_mul_ovf, 8), u32::MAX);
        assert_eq!(k.m.known_u32_max(v_urem, 8), 4);
        assert_eq!(k.m.known_u32_max(v_udiv, 8), 1023 / 2);
        assert_eq!(k.m.known_u32_max(v_add_ok, 8), 159);
        assert_eq!(k.m.known_u32_max(v_flat, 0), u32::MAX);

        // S5: f32 nonzero-finite & max_abs_f32 / is_provably_finite_f32 checks.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let ter_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        k.m.ptr(ter_f32_ty);
        let ter_f32 = k.m.function("dx.op.tertiary.f32", ter_f32_ty, Some(Attr::ReadNone), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f1_5 = k.m.f32(1.5f32.to_bits());
        let fn2 = k.m.f32((-2.0f32).to_bits());
        let f_sub = k.m.f32(1);
        let f_huge = k.m.f32(1.0e20f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let op6 = k.m.i32(6);
        let op7 = k.m.i32(7);
        let op13 = k.m.i32(13);
        let op35 = k.m.i32(35);
        let op36 = k.m.i32(36);
        let op46 = k.m.i32(46);

        let nz_sel_ok = k.m.select(k.b, cond, f1_5, fn2);
        let nz_sel_bad = k.m.select(k.b, cond, f1_5, f0);
        let nz_neg = k.m.bin(k.b, Bin::Sub, f0, f1_5);
        let nz_fabs = k.m.call(k.b, unary_f32, vec![op6, fn2]);
        let nz_fabs_zero = k.m.call(k.b, unary_f32, vec![op6, f0]);

        assert!(k.m.is_provably_nonzero_finite_f32(f1_5));
        assert!(!k.m.is_provably_nonzero_finite_f32(f0));
        assert!(!k.m.is_provably_nonzero_finite_f32(f_sub));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_sel_ok));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_sel_bad));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_neg));
        assert!(k.m.is_provably_nonzero_finite_f32(nz_fabs));
        assert!(!k.m.is_provably_nonzero_finite_f32(nz_fabs_zero));

        let f_ui = k.m.cast(k.b, Cast::UiToFp, x, f32t);
        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_sin_ok = k.m.call(k.b, unary_f32, vec![op13, f_sat]);
        let f_sin_bad = k.m.call(k.b, unary_f32, vec![op13, f_unk]);
        let f_add = k.m.bin(k.b, Bin::Add, f_sat, f1_5);
        let f_mul_ok = k.m.bin(k.b, Bin::Mul, f_sat, fn2);
        let f_mul_ovf = k.m.bin(k.b, Bin::Mul, f_huge, f_huge);
        let f_mad_ok = k.m.call(k.b, ter_f32, vec![op46, f_sat, fn2, f1_5]);
        let f_clamp = {
            let lo = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
            k.m.call(k.b, bin_f32, vec![op36, lo, f1])
        };

        // Acyclic diamond PHI vs cyclic loop PHI.
        let b_l = k.m.new_block();
        let b_r = k.m.new_block();
        let b_j = k.m.new_block();
        let b_loop = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_l, b_r));
        k.m.terminate(b_l, Term::Br(b_j));
        k.m.terminate(b_r, Term::Br(b_j));
        let phi_acyc = k.m.phi(b_j, f32t);
        k.m.set_phi(phi_acyc, vec![(f_sat, b_l), (f1_5, b_r)]);
        k.m.terminate(b_j, Term::Br(b_loop));
        let phi_cyc = k.m.phi(b_loop, f32t);
        let cyc_next = k.m.bin(b_loop, Bin::Add, phi_cyc, f1);
        k.m.set_phi(phi_cyc, vec![(f0, b_j), (cyc_next, b_loop)]);
        k.m.terminate(b_loop, Term::Ret);

        let _ = (i1t, i8t);
        assert!(k.m.is_provably_finite_f32(f_ui, 6));
        assert!(k.m.is_provably_finite_f32(f_sat, 6));
        assert!(k.m.is_provably_finite_f32(f_sin_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sin_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_add, 6));
        assert!(k.m.is_provably_finite_f32(f_mul_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_mul_ovf, 6), "1e20 * 1e20 exceeds finite bound");
        assert!(k.m.is_provably_finite_f32(f_mad_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_clamp, 6));
        assert!(k.m.is_provably_finite_f32(phi_acyc, 6), "acyclic finite PHI must be finite");
        assert!(!k.m.is_provably_finite_f32(phi_cyc, 6), "cyclic loop PHI must be rejected");
    }

    #[test]
    fn p3c2_wider_mask_narrowing_cse_and_post_clamp_s3c_coalescing() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind =
            m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap =
            m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty =
            m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store =
            m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c8 = m.i32(8);
        let c11 = m.i32(11);
        let c12 = m.i32(12);
        let c16 = m.i32(16);
        let c255 = m.i32(255);
        let guard = m.i32(0x7fff_ffc0);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props_srv = m.aggregate(props_ty, &[c11, c0]);
        let b_false = m.bool(false);
        let op_bind = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_umin = m.i32(40);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);
        let mask3 = m.i8(3);
        let mask15 = m.i8(15);

        let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
        let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_srv]);

        // 1. Wider-mask narrowing CSE: mask=15 followed by mask=1 and mask=3 (no status extract).
        let r_wide = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask15, c4]);
        let v_w0 = m.extract(b, r_wide, 0);
        let r_n1 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_n1 = m.extract(b, r_n1, 0);
        let r_n3 = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask3, c4]);
        let v_n3 = m.extract(b, r_n3, 1);
        // Negative: mask=1 WITH status extract (lane 4) must NOT narrow to mask=15!
        let r_status = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let v_st0 = m.extract(b, r_status, 0);
        let v_st4 = m.extract(b, r_status, 4);

        // 2. Post-clamp S3c coalescing on SLOT_TABLES (16B-aligned base -> mask=15, align=16).
        let dyn_idx = m.bin(b, Bin::And, v_w0, c255);
        let base16 = m.bin(b, Bin::Shl, dyn_idx, c4);
        let off_4 = m.bin(b, Bin::Add, base16, c4);
        let off_8 = m.bin(b, Bin::Or, base16, c8);
        let off_12 = m.bin(b, Bin::Add, base16, c12);
        let c_l0 = m.call(b, f_load, vec![op_load, h_tbl, base16, undef, mask1, c4]);
        let c_l1 = m.call(b, f_load, vec![op_load, h_tbl, off_4, undef, mask1, c4]);
        let c_l2 = m.call(b, f_load, vec![op_load, h_tbl, off_8, undef, mask1, c4]);
        let c_l3 = m.call(b, f_load, vec![op_load, h_tbl, off_12, undef, mask1, c4]);
        let cv0 = m.extract(b, c_l0, 0);
        let cv1 = m.extract(b, c_l1, 0);
        let cv2 = m.extract(b, c_l2, 0);
        let cv3 = m.extract(b, c_l3, 0);

        // 3a. POSITIVE: Post-clamp S3c coalescing on direct `heap_view_slot()` handle (2 dwords -> mask=3, align=16).
        let heap_slot = m.i32(heap_view_slot());
        let h_heap_raw = m.call(b, f_heap, vec![op_heap, heap_slot, b_false, b_false]);
        let h_heap = m.call(b, f_ann, vec![op_ann, h_heap_raw, props_srv]);
        let hd0 = m.call(b, f_load, vec![op_load, h_heap, base16, undef, mask1, c4]);
        let hd1 = m.call(b, f_load, vec![op_load, h_heap, off_4, undef, mask1, c4]);
        let hdv0 = m.extract(b, hd0, 0);
        let hdv1 = m.extract(b, hd1, 0);

        // 3b. POSITIVE: Generic heap raw SRV (`Select(in_heap, heap_slot, dyn_idx)`,
        //     `props0 == 11`, D3D12 per-dword OOB) safely coalesces into mask=3, align=16!
        let in_heap = m.cmp(b, pred::SLT, v_w0, c0);
        let slot_sel = m.select(b, in_heap, heap_slot, dyn_idx);
        let at_sel = m.select(b, in_heap, base16, c0);
        let h_const_raw = m.call(b, f_heap, vec![op_heap, slot_sel, b_false, b_false]);
        let h_const = m.call(b, f_ann, vec![op_ann, h_const_raw, props_srv]);
        let at_p4 = m.bin(b, Bin::Add, at_sel, c4);
        let tc0 = m.call(b, f_load, vec![op_load, h_const, at_sel, undef, mask1, c4]);
        let tc1 = m.call(b, f_load, vec![op_load, h_const, at_p4, undef, mask1, c4]);
        let tcv0 = m.extract(b, tc0, 0);
        let tcv1 = m.extract(b, tc1, 0);

        // 3c. NEGATIVE: Heap UAV (`props0 == 0x100b`) must NOT coalesce!
        let c100b = m.i32(0x100b);
        let props_uav = m.aggregate(props_ty, &[c100b, c0]);
        let h_heap_uav_raw = m.call(b, f_heap, vec![op_heap, dyn_idx, b_false, b_false]);
        let h_heap_uav = m.call(b, f_ann, vec![op_ann, h_heap_uav_raw, props_uav]);
        let hu0 = m.call(b, f_load, vec![op_load, h_heap_uav, c0, undef, mask1, c4]);
        let hu1 = m.call(b, f_load, vec![op_load, h_heap_uav, c4, undef, mask1, c4]);
        let huv0 = m.extract(b, hu0, 0);
        let huv1 = m.extract(b, hu1, 0);

        // 4. NEGATIVE: separately clamped UMin(x, 0x7fff_ffc0) and UMin(x + 4, 0x7fff_ffc0) MUST NOT coalesce!
        let x_plus4 = m.bin(b, Bin::Add, v_st0, c4);
        let cl0 = m.call(b, f_bin, vec![op_umin, v_st0, guard]);
        let cl1 = m.call(b, f_bin, vec![op_umin, x_plus4, guard]);
        let u_l0 = m.call(b, f_load, vec![op_load, h_tbl, cl0, undef, mask1, c4]);
        let u_l1 = m.call(b, f_load, vec![op_load, h_tbl, cl1, undef, mask1, c4]);
        let uv0 = m.extract(b, u_l0, 0);
        let uv1 = m.extract(b, u_l1, 0);

        // 5. Reverse order in BB (off+4 before off+0): AlignedGranule16 (`h_heap`) stays separate
        //    while HostTable (`h_tbl`) safely hoists off+0 before off+4 and coalesces to mask=3!
        let c32 = m.i32(32);
        let c36 = m.i32(36);
        let rev1 = m.call(b, f_load, vec![op_load, h_heap, c36, undef, mask1, c4]);
        let rev0 = m.call(b, f_load, vec![op_load, h_heap, c32, undef, mask1, c4]);
        let rv1 = m.extract(b, rev1, 0);
        let rv0 = m.extract(b, rev0, 0);
        let trev1 = m.call(b, f_load, vec![op_load, h_tbl, c36, undef, mask1, c4]);
        let trev0 = m.call(b, f_load, vec![op_load, h_tbl, c32, undef, mask1, c4]);
        let trv1 = m.extract(b, trev1, 0);
        let trv0 = m.extract(b, trev0, 0);

        // 6. Distance limit: HostTable (`SLOT_TABLES`) relaxes distance to 512 (coalesces across
        //    26 padding ops into mask=3, align=16), while AlignedGranule16 (`h_heap`) stays capped
        //    at 24 (MUST NOT coalesce across 26 padding ops).
        let c64 = m.i32(64);
        let c68 = m.i32(68);
        let far0 = m.call(b, f_load, vec![op_load, h_tbl, c64, undef, mask1, c4]);
        let fv0 = m.extract(b, far0, 0);
        let far_h0 = m.call(b, f_load, vec![op_load, h_heap, c64, undef, mask1, c4]);
        let fhv0 = m.extract(b, far_h0, 0);
        let mut pad = m.bin(b, Bin::Add, fv0, fhv0);
        for step in 0..26u32 {
            let (op, rhs) = if step.is_multiple_of(2) {
                (Bin::Add, v_w0)
            } else {
                (Bin::Xor, v_st0)
            };
            pad = m.bin(b, op, pad, rhs);
        }
        let far1 = m.call(b, f_load, vec![op_load, h_tbl, c68, undef, mask1, c4]);
        let fv1 = m.extract(b, far1, 0);
        let far_h1 = m.call(b, f_load, vec![op_load, h_heap, c68, undef, mask1, c4]);
        let fhv1 = m.extract(b, far_h1, 0);

        // 7. NEGATIVE: UAV narrowing works before store, NOT across store.
        let uav_w = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask15, c4]);
        let uav_n_before = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v0 = m.extract(b, uav_w, 0);
        let uav_v1 = m.extract(b, uav_n_before, 0);
        let mut acc = v_w0;
        for v in [
            v_n1, v_n3, v_st0, v_st4, cv0, cv1, cv2, cv3, hdv0, hdv1, tcv0, tcv1, huv0, huv1, uv0,
            uv1, rv0, rv1, trv0, trv1, pad, fv1, fhv1, uav_v0, uav_v1,
        ] {
            acc = m.bin(b, Bin::Add, acc, v);
        }
        m.call(b, f_store, vec![op_store, h_uav, c16, undef, acc, acc, acc, acc, mask15, c4]);
        let uav_n_after = m.call(b, f_load, vec![op_load, h_uav, c0, undef, mask1, c4]);
        let uav_v2 = m.extract(b, uav_n_after, 0);
        m.call(
            b,
            f_store,
            vec![op_store, h_uav, c0, undef, uav_v2, uav_v2, uav_v2, uav_v2, mask15, c4],
        );
        m.terminate(b, Term::Ret);

        m.optimise(ALL);

        let raw_loads: Vec<(V, V, u8, u32)> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &m.insts[id as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((
                        args[1],
                        args[2],
                        m.int_k(args[4]).unwrap().1 as u8,
                        m.int_k(args[5]).unwrap().1 as u32,
                    ))
                }
                _ => None,
            })
            .collect();

        // Expected surviving rawBufferLoad.i32 calls (16 total):
        //  1) h_tbl @ c0 mask=3 (r_wide; r_n1 & r_n3 narrowed into it, dead lanes 2..3 trimmed!)
        //  2) h_tbl @ c0 mask=1  (r_status; kept because lane 4 status is extracted!)
        //  3) h_tbl @ base16 mask=15 align=16 (4 scalar loads coalesced into 1!)
        //  4) h_heap @ base16 mask=3 align=8 (2 direct heap_view_slot scalar loads coalesced, capped to 8B width!)
        //  5) h_const @ at_sel mask=3 align=8 (generic heap raw SRV coalesced, capped to 8B width!)
        //  6-7) h_heap_uav @ c0 mask=1 AND c4 mask=1 (heap UAV NOT coalesced!)
        //  8-9) h_tbl @ UMin(v_st0, CAP) AND UMin(v_st0 + 4, CAP) (unbounded v_st0 + 4 can wrap u32 -> NOT hoisted!)
        // 10) h_heap @ c32 mask=3 align=8 (AlignedGranule16 OOO within same 16B granule coalesces!)
        // 11) h_tbl @ c32 mask=3 align=8 (HostTable reverse order hoists c32 before c36 & coalesces!)
        // 12) h_tbl @ c64 mask=3 align=8 (HostTable coalesces across 26 padding ops!)
        // 13-14) h_heap @ c64 mask=1 AND h_heap @ c68 mask=1 (AlignedGranule16 distance > 24 NOT coalesced!)
        // 15) h_uav @ c0 mask=1 (uav_n_before narrowed into uav_w, dead lanes 1..3 trimmed!)
        // 16) h_uav @ c0 mask=1  (after store, NOT narrowed across store!)
        assert_eq!(
            raw_loads.len(),
            16,
            "unexpected rawBufferLoad.i32 count: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == base16 && mk == 15 && al == 16),
            "4 adjacent SLOT_TABLES scalar loads must coalesce to mask=15, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_heap && off == base16 && mk == 3 && al == 8),
            "2 adjacent direct heap_view_slot scalar loads must coalesce to mask=3, align=8: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_const && off == at_sel && mk == 3 && al == 8),
            "generic heap raw SRV (`props0 == 11`) must coalesce to mask=3, align=8: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, _, mk, _)| h == h_heap_uav && mk == 1).count(),
            2,
            "heap UAV (`props0 == 0x100b`) must NOT coalesce: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_heap && off == c32 && mk == 3 && al == 8),
            "AlignedGranule16 OOO loads in same 16B granule must coalesce to mask=3, align=8: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == c64 && mk == 3 && al == 8),
            "HostTable loads separated by 26 body instructions must coalesce with align capped at 8: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, mk, _)| h == h_heap && (off == c64 || off == c68) && mk == 1).count(),
            2,
            "AlignedGranule16 loads separated by > 24 body instructions must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, ..)| h == h_uav).count(),
            2,
            "UAV load before store narrows, load after store stays separate: {raw_loads:?}"
        );
        m.write();
    }

    #[test]
    fn p4_3_select_i1_absorption_and_learn_common_conjunct() {
        // 1. learn(Op::Select) common-conjunct & common-disjunct (FACTS | DEAD only, no FOLD).
        let mut k1 = kit();
        let (z0, z1, z2, z3) = (k1.m.i32(0), k1.m.i32(1), k1.m.i32(2), k1.m.i32(3));
        let (bt, bf) = (k1.m.bool(true), k1.m.bool(false));
        let r0 = k1.m.call(k1.b, k1.reads, vec![z0, z0]);
        let r1 = k1.m.call(k1.b, k1.reads, vec![z0, z1]);
        let r2 = k1.m.call(k1.b, k1.reads, vec![z0, z2]);
        let r3 = k1.m.call(k1.b, k1.reads, vec![z0, z3]);
        let a = k1.m.cmp(k1.b, pred::NE, r0, z0);
        let b = k1.m.cmp(k1.b, pred::NE, r1, z0);
        let c = k1.m.cmp(k1.b, pred::NE, r2, z0);
        let d = k1.m.cmp(k1.b, pred::NE, r3, z0);

        // 1a: select(c, a, and(a, b)) -> holds=true learns a=true (not b/c); holds=false learns nothing.
        let ab_and = k1.m.bin(k1.b, Bin::And, a, b);
        let sel_cc1 = k1.m.select(k1.b, c, a, ab_and);
        let b1_t = k1.m.new_block();
        let b1_f = k1.m.new_block();
        k1.m.terminate(k1.b, Term::CondBr(sel_cc1, b1_t, b1_f));

        let t1_a = k1.m.select(b1_t, a, z1, z0);
        let t1_b = k1.m.select(b1_t, b, z1, z0);
        let t1_c = k1.m.select(b1_t, c, z1, z0);
        k1.m.call(b1_t, k1.writes, vec![t1_a, t1_b]);
        k1.m.call(b1_t, k1.writes, vec![t1_c, z0]);
        k1.m.terminate(b1_t, Term::Ret);

        // 1b: inside b1_f (where a is NOT learned), test select(c, and(a, d), and(b, a)).
        let f1_a = k1.m.select(b1_f, a, z1, z0);
        k1.m.call(b1_f, k1.writes, vec![f1_a, z0]);
        let ad_and = k1.m.bin(b1_f, Bin::And, a, d);
        let ba_and = k1.m.bin(b1_f, Bin::And, b, a);
        let sel_cc2 = k1.m.select(b1_f, c, ad_and, ba_and);
        let b2_t = k1.m.new_block();
        let b2_f = k1.m.new_block();
        k1.m.terminate(b1_f, Term::CondBr(sel_cc2, b2_t, b2_f));

        let t2_a = k1.m.select(b2_t, a, z1, z0);
        let t2_d = k1.m.select(b2_t, d, z1, z0);
        k1.m.call(b2_t, k1.writes, vec![t2_a, t2_d]);
        k1.m.terminate(b2_t, Term::Ret);

        // 1c: inside b2_f, test common disjunct select(c, a, or(a, b)) -> holds=false learns a=false.
        let ab_or = k1.m.bin(b2_f, Bin::Or, a, b);
        let sel_cd1 = k1.m.select(b2_f, c, a, ab_or);
        let b3_t = k1.m.new_block();
        let b3_f = k1.m.new_block();
        k1.m.terminate(b2_f, Term::CondBr(sel_cd1, b3_t, b3_f));

        let t3_a = k1.m.select(b3_t, a, z1, z0);
        k1.m.call(b3_t, k1.writes, vec![t3_a, z0]);
        // 1d: inside b3_t (where a is NOT learned), test select(c, or(d, a), or(a, b)).
        let da_or = k1.m.bin(b3_t, Bin::Or, d, a);
        let sel_cd2 = k1.m.select(b3_t, c, da_or, ab_or);
        let b4_t = k1.m.new_block();
        let b4_f = k1.m.new_block();
        k1.m.terminate(b3_t, Term::CondBr(sel_cd2, b4_t, b4_f));

        k1.m.call(b4_t, k1.writes, vec![z1, z0]);
        k1.m.terminate(b4_t, Term::Ret);

        let f4_a = k1.m.select(b4_f, a, z1, z0);
        let f4_d = k1.m.select(b4_f, d, z1, z0);
        k1.m.call(b4_f, k1.writes, vec![f4_a, f4_d]);
        k1.m.terminate(b4_f, Term::Ret);

        let f3_a = k1.m.select(b3_f, a, z1, z0);
        let f3_b = k1.m.select(b3_f, b, z1, z0);
        k1.m.call(b3_f, k1.writes, vec![f3_a, f3_b]);
        k1.m.terminate(b3_f, Term::Ret);

        k1.m.optimise(FACTS | DEAD);
        let sel_cond = |m: &Module, v: V| -> V {
            let V::Inst(id) = v else { unreachable!() };
            match m.insts[id as usize].op {
                Op::Select(cond, ..) => cond,
                _ => panic!("expected select"),
            }
        };
        assert_eq!(sel_cond(&k1.m, t1_a), bt, "select(c, a, a&b)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t1_b), b, "select(c, a, a&b)==true must not learn b");
        assert_eq!(sel_cond(&k1.m, t1_c), c, "select(c, a, a&b)==true must not learn c");
        assert_eq!(sel_cond(&k1.m, f1_a), a, "select(c, a, a&b)==false must not learn a");
        assert_eq!(sel_cond(&k1.m, t2_a), bt, "select(c, a&d, b&a)==true must learn a=true");
        assert_eq!(sel_cond(&k1.m, t2_d), d, "select(c, a&d, b&a)==true must not learn d");
        assert_eq!(sel_cond(&k1.m, t3_a), a, "select(c, a, a|b)==true must not learn a");
        assert_eq!(sel_cond(&k1.m, f3_a), bf, "select(c, a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f3_b), b, "select(c, a, a|b)==false must not learn b");
        assert_eq!(sel_cond(&k1.m, f4_a), bf, "select(c, d|a, a|b)==false must learn a=false");
        assert_eq!(sel_cond(&k1.m, f4_d), d, "select(c, d|a, a|b)==false must not learn d");
        k1.m.write();

        // 2. Zero-alloc simplify() select i1 rules (FOLD | DEAD, zero new inst allocations).
        let mut k2 = kit();
        let i1t = k2.m.int(1);
        let (q0, q1, q2, q3) = (k2.m.i32(0), k2.m.i32(1), k2.m.i32(2), k2.m.i32(3));
        let (qt, qu) = (k2.m.bool(true), k2.m.undef(i1t));
        let v0 = k2.m.call(k2.b, k2.reads, vec![q0, q0]);
        let v1 = k2.m.call(k2.b, k2.reads, vec![q0, q1]);
        let v2 = k2.m.call(k2.b, k2.reads, vec![q0, q2]);
        let v3 = k2.m.call(k2.b, k2.reads, vec![q0, q3]);
        let sc = k2.m.cmp(k2.b, pred::NE, v0, q0);
        let sa = k2.m.cmp(k2.b, pred::NE, v1, q0);
        let sb = k2.m.cmp(k2.b, pred::NE, v2, q0);
        let sx = k2.m.cmp(k2.b, pred::NE, v3, q0);
        let not_sc = k2.m.bin(k2.b, Bin::Xor, sc, qt);

        let and_cx = k2.m.bin(k2.b, Bin::And, sc, sx);
        let or_cx = k2.m.bin(k2.b, Bin::Or, sc, sx);
        let and_a_notc = k2.m.bin(k2.b, Bin::And, sa, not_sc);
        let or_a_c = k2.m.bin(k2.b, Bin::Or, sa, sc);
        let and_a_c = k2.m.bin(k2.b, Bin::And, sa, sc);

        let s_ccf = k2.m.select(k2.b, sc, sc, sb);
        let s_ctc = k2.m.select(k2.b, sc, sa, sc);
        let s_and_f = k2.m.select(k2.b, sc, sa, and_cx);
        let s_or_t = k2.m.select(k2.b, sc, or_cx, sb);
        let s_peel_t = k2.m.select(k2.b, sc, and_cx, sb);
        let s_peel_f = k2.m.select(k2.b, sc, sa, or_cx);
        let s_id_notc = k2.m.select(k2.b, sc, sa, and_a_notc);
        let s_id_orc = k2.m.select(k2.b, sc, sa, or_a_c);
        let s_id_andc = k2.m.select(k2.b, sc, and_a_c, sa);
        let s_undef_f = k2.m.select(k2.b, sc, sc, qu);
        let s_undef_t = k2.m.select(k2.b, sc, qu, and_cx);

        // Keep `and_a_notc` multi-use so `simplify()` (not `factor_select_i1`) collapses `s_id_notc`.
        let p_multi_notc = k2.m.select(k2.b, and_a_notc, q1, q0);
        let p_id_notc = k2.m.select(k2.b, s_id_notc, q1, q0);
        let p_id_orc = k2.m.select(k2.b, s_id_orc, q1, q0);
        let p_id_andc = k2.m.select(k2.b, s_id_andc, q1, q0);
        for v in [
            s_ccf,
            s_ctc,
            s_and_f,
            s_or_t,
            s_peel_t,
            s_peel_f,
            s_undef_f,
            s_undef_t,
        ] {
            let w = k2.m.select(k2.b, v, q1, q0);
            k2.m.call(k2.b, k2.writes, vec![w, q0]);
        }
        k2.m.call(k2.b, k2.writes, vec![p_multi_notc, p_id_notc]);
        k2.m.call(k2.b, k2.writes, vec![p_id_orc, p_id_andc]);
        k2.m.terminate(k2.b, Term::Ret);

        let insts_before = k2.m.insts.len();
        k2.m.optimise(FOLD | DEAD);
        assert_eq!(k2.m.insts.len(), insts_before, "simplify() must allocate zero instructions");

        fn op_of<'a>(m: &'a Module, v: V) -> &'a Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &m.insts[id as usize].op
        }
        assert!(matches!(op_of(&k2.m, s_ccf), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(op_of(&k2.m, s_ctc), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_and_f), Op::Bin(Bin::And, x, y) if *x == sc && *y == sa));
        assert!(matches!(op_of(&k2.m, s_or_t), Op::Bin(Bin::Or, x, y) if *x == sc && *y == sb));
        assert!(matches!(
            op_of(&k2.m, s_peel_t),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sx && *ff == sb
        ));
        assert!(matches!(
            op_of(&k2.m, s_peel_f),
            Op::Select(cc, tt, ff) if *cc == sc && *tt == sa && *ff == sx
        ));
        assert_eq!(sel_cond(&k2.m, p_id_notc), sa, "select(c, a, a & !c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_orc), sa, "select(c, a, a | c) must collapse to a");
        assert_eq!(sel_cond(&k2.m, p_id_andc), sa, "select(c, a & c, a) must collapse to a");
        assert!(
            matches!(op_of(&k2.m, s_undef_f), Op::Select(_, _, ff) if *ff == qu),
            "select(c, c, undef) must not rewrite to or"
        );
        assert!(
            matches!(op_of(&k2.m, s_undef_t), Op::Select(_, tt, _) if *tt == qu),
            "select(c, undef, and(c, x)) must not rewrite to and"
        );
        k2.m.write();

        // 3. factor_select_i1() single-use in-place rewrite + multi-use & dominance guards.
        let mut k3 = kit();
        let (p0, p1, p2, p3) = (k3.m.i32(0), k3.m.i32(1), k3.m.i32(2), k3.m.i32(3));
        let m0 = k3.m.call(k3.b, k3.reads, vec![p0, p0]);
        let m1 = k3.m.call(k3.b, k3.reads, vec![p0, p1]);
        let m2 = k3.m.call(k3.b, k3.reads, vec![p0, p2]);
        let m3 = k3.m.call(k3.b, k3.reads, vec![p0, p3]);
        let fa = k3.m.cmp(k3.b, pred::NE, m0, p0);
        let fb = k3.m.cmp(k3.b, pred::NE, m1, p0);
        let fc_early = k3.m.cmp(k3.b, pred::NE, m2, p0);

        // 3a. Single-use `and(a, b)` with dominating `c_early`: rewrites in place to `and(a, or(c, b))`.
        let u_and = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_and = k3.m.select(k3.b, fc_early, fa, u_and);

        // 3b. Multi-use `and(a, b)`: MUST NOT rewrite!
        let u_multi = k3.m.bin(k3.b, Bin::And, fa, fb);
        let sel_multi = k3.m.select(k3.b, fc_early, fa, u_multi);

        // 3c. Single-use `and(a, b)` where `c_late` is defined AFTER `u_late`: MUST NOT rewrite!
        let u_late = k3.m.bin(k3.b, Bin::And, fa, fb);
        let fc_late = k3.m.cmp(k3.b, pred::NE, m3, p0);
        let sel_late = k3.m.select(k3.b, fc_late, fa, u_late);

        let w_u_multi = k3.m.select(k3.b, u_multi, p1, p0);
        let w_sel_multi = k3.m.select(k3.b, sel_multi, p1, p0);
        let w_sel_late = k3.m.select(k3.b, sel_late, p1, p0);
        k3.m.call(k3.b, k3.writes, vec![w_u_multi, w_sel_multi]);
        k3.m.call(k3.b, k3.writes, vec![w_sel_late, p0]);

        let bf_t = k3.m.new_block();
        let bf_f = k3.m.new_block();
        let bf2_t = k3.m.new_block();
        let bf2_f = k3.m.new_block();
        k3.m.terminate(k3.b, Term::CondBr(sel_and, bf_t, bf_f));

        let check_a_t = k3.m.select(bf_t, fa, p1, p0);
        k3.m.call(bf_t, k3.writes, vec![check_a_t, p0]);
        k3.m.terminate(bf_t, Term::Ret);

        // 3d. Dual single-use `or(a, b)` with cross-block dominating `c_early`: rewrites to `or(a, and(c, b))`.
        let u_or = k3.m.bin(bf_f, Bin::Or, fa, fb);
        let sel_or = k3.m.select(bf_f, fc_early, u_or, fa);
        k3.m.terminate(bf_f, Term::CondBr(sel_or, bf2_t, bf2_f));

        k3.m.call(bf2_t, k3.writes, vec![p1, p0]);
        k3.m.terminate(bf2_t, Term::Ret);

        let check_a_f = k3.m.select(bf2_f, fa, p1, p2);
        k3.m.call(bf2_f, k3.writes, vec![check_a_f, p0]);
        k3.m.terminate(bf2_f, Term::Ret);

        let k3_insts_before = k3.m.insts.len();
        k3.m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(k3.m.insts.len(), k3_insts_before, "factor_select_i1 must allocate zero instructions");

        assert!(matches!(op_of(&k3.m, u_and), Op::Bin(Bin::Or, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_and), Op::Bin(Bin::And, x, y) if *x == fa && *y == u_and));
        assert_eq!(stores(&k3.m, bf_t), [[p1, p0]], "factored And unlocks learn(a=true)");

        assert!(matches!(op_of(&k3.m, u_or), Op::Bin(Bin::And, x, y) if *x == fc_early && *y == fb));
        assert!(matches!(op_of(&k3.m, sel_or), Op::Bin(Bin::Or, x, y) if *x == fa && *y == u_or));
        assert_eq!(stores(&k3.m, bf2_f), [[p2, p0]], "factored Or unlocks learn(a=false)");

        assert!(
            matches!(op_of(&k3.m, u_multi), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "multi-use and(a, b) must NOT be mutated in place"
        );
        assert!(
            matches!(op_of(&k3.m, sel_multi), Op::Select(cc, tt, ff) if *cc == fc_early && *tt == fa && *ff == u_multi),
            "select of multi-use and(a, b) must remain Select"
        );
        assert!(
            matches!(op_of(&k3.m, u_late), Op::Bin(Bin::And, x, y) if *x == fa && *y == fb),
            "u_late must NOT be mutated when c_late does not dominate it"
        );
        assert!(
            matches!(op_of(&k3.m, sel_late), Op::Select(cc, tt, ff) if *cc == fc_late && *tt == fa && *ff == u_late),
            "select with non-dominating c_late must remain Select"
        );
        k3.m.write();
    }

    /// The legacy-multiply selects keep their compares for finite factors of unknown
    /// sign with every `LARP_HOST_FLOAT` bit: `select(b == 0, 0, a * b)` and
    /// `select(a == 0 || b == 0, 0, a * b)` give +0 for `a = -3, b = 0`, the plain
    /// product -0.
    #[test]
    fn legacy_mul_selects_of_signed_finite_factors_stay() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));
        for bits in [0, 2, 7] {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k = kit();
            let (i32t, f32t) = (k.m.int(32), k.m.float());
            let (z0, z1) = (k.m.i32(0), k.m.i32(1));
            let a_i = k.m.call(k.b, k.reads, vec![z0, z0]);
            let b_i = k.m.call(k.b, k.reads, vec![z0, z1]);
            // Finite (|x| <= 2^31) and of either sign.
            let a = k.m.cast(k.b, Cast::SiToFp, a_i, f32t);
            let b = k.m.cast(k.b, Cast::SiToFp, b_i, f32t);
            let f0 = k.m.f32(0.0f32.to_bits());
            let m_half = k.m.bin(k.b, Bin::Mul, a, b);
            let b_zero = k.m.cmp(k.b, pred::OEQ, b, f0);
            let half = k.m.select(k.b, b_zero, f0, m_half);
            let m_full = k.m.bin(k.b, Bin::Mul, a, b);
            let a_zero = k.m.cmp(k.b, pred::OEQ, a, f0);
            let b_zero2 = k.m.cmp(k.b, pred::OEQ, b, f0);
            let either = k.m.bin(k.b, Bin::Or, a_zero, b_zero2);
            let full = k.m.select(k.b, either, f0, m_full);
            let out0 = k.m.cast(k.b, Cast::Bitcast, half, i32t);
            let out1 = k.m.cast(k.b, Cast::Bitcast, full, i32t);
            k.m.call(k.b, k.writes, vec![out0, out1]);
            k.m.terminate(k.b, Term::Ret);
            k.m.optimise(ALL);
            let body = &k.m.blocks[k.b].body;
            let count = |f: fn(&Op) -> bool| body.iter().filter(|&&id| f(&k.m.insts[id as usize].op)).count();
            // (the two products and the zero compares of `b` may merge; each select stays)
            assert_eq!(count(|op| matches!(op, Op::Select(..))), 2, "bits={bits}: both selects must stay");
            assert!(count(|op| matches!(op, Op::Cmp(..))) >= 2, "bits={bits}: compares of a and b must stay");
            k.m.write();
        }
    }

    #[test]
    fn p3c3a_rsqrt_fmax_samplecmp_finiteness_and_post_fold_legacy_mul() {
        struct FloatBitsGuard(Option<u32>);
        impl Drop for FloatBitsGuard {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _guard = FloatBitsGuard(crate::emit::lower::set_test_host_float_bits(Some(0)));

        // 1. Extended known_u32_max (Phi, Ubfe, Shl+LShr) & f32 finiteness/nonzero bounds.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let (k0, k1, k4, k6, k10, k24, k25, k255) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(4),
            k.m.i32(6),
            k.m.i32(10),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(255),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k0, k1]);
        let cond = k.m.cmp(k.b, pred::NE, x, k0);

        let ter_i32_ty = k.m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        k.m.ptr(ter_i32_ty);
        let ter_i32 = k.m.function("dx.op.tertiary.i32", ter_i32_ty, Some(Attr::ReadNone), false);
        let op52 = k.m.i32(52);
        let ubfe6 = k.m.call(k.b, ter_i32, vec![op52, k6, k4, x]);
        let ubfe0 = k.m.call(k.b, ter_i32, vec![op52, k0, k4, x]);
        let shl24 = k.m.bin(k.b, Bin::Shl, x, k24);
        let shl_lshr = k.m.bin(k.b, Bin::LShr, shl24, k24);
        assert_eq!(k.m.known_u32_max(ubfe6, 12), 63);
        assert_eq!(k.m.known_u32_max(ubfe0, 12), 0);
        assert_eq!(k.m.known_u32_max(shl_lshr, 12), 255);

        // Acyclic vs cyclic integer PHI in known_u32_max.
        let b_a = k.m.new_block();
        let b_b = k.m.new_block();
        let b_j = k.m.new_block();
        let b_lp = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, b_a, b_b));
        k.m.terminate(b_a, Term::Br(b_j));
        k.m.terminate(b_b, Term::Br(b_j));
        let iphi_acyc = k.m.phi(b_j, i32t);
        k.m.set_phi(iphi_acyc, vec![(k10, b_a), (k25, b_b)]);
        k.m.terminate(b_j, Term::Br(b_lp));
        let iphi_cyc = k.m.phi(b_lp, i32t);
        let iphi_next = k.m.bin(b_lp, Bin::Add, iphi_cyc, k1);
        k.m.set_phi(iphi_cyc, vec![(k0, b_j), (iphi_next, b_lp)]);
        k.m.terminate(b_lp, Term::Ret);
        assert_eq!(k.m.known_u32_max(iphi_acyc, 12), 25);
        assert_eq!(k.m.known_u32_max(iphi_cyc, 12), u32::MAX);

        // Float bounds: Rsqrt, FDiv, Sqrt, Exp, Log, Dot3, SampleCmp, UiToFp tightening.
        let unary_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        k.m.ptr(unary_f32_ty);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
        let bin_f32_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t]);
        k.m.ptr(bin_f32_ty);
        let bin_f32 = k.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
        let dot3_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t, f32t, f32t, f32t]);
        k.m.ptr(dot3_ty);
        let dot3_fn = k.m.function("dx.op.dot3.f32", dot3_ty, Some(Attr::ReadNone), false);
        let res_ret_f32 = k.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let scmp_ty = k.m.func_ty(res_ret_f32, vec![i32t, f32t]);
        k.m.ptr(scmp_ty);
        let scmp_fn =
            k.m.function("dx.op.sampleCmpLevelZero.f32", scmp_ty, Some(Attr::ReadOnly), false);

        let f0 = k.m.f32(0.0f32.to_bits());
        let feps = k.m.f32(1e-6f32.to_bits());
        let f1 = k.m.f32(1.0f32.to_bits());
        let f10 = k.m.f32(10.0f32.to_bits());
        let f_unk = k.m.cast(k.b, Cast::Bitcast, x, f32t);
        let f_unk2 = k.m.cast(k.b, Cast::Bitcast, y, f32t);
        let (op7, op21, op23, op24, op25, op35, op36, op55, op65) = (
            k.m.i32(7),
            k.m.i32(21),
            k.m.i32(23),
            k.m.i32(24),
            k.m.i32(25),
            k.m.i32(35),
            k.m.i32(36),
            k.m.i32(55),
            k.m.i32(65),
        );

        let f_sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let f_fmax_eps = k.m.call(k.b, bin_f32, vec![op35, f_unk, feps]);
        let f_fmax_zero = k.m.call(k.b, bin_f32, vec![op35, f_unk, f0]);
        let f_clamp_pos = k.m.call(k.b, bin_f32, vec![op36, f_fmax_eps, f1]);
        let f_rsqrt_ok = k.m.call(k.b, unary_f32, vec![op25, f_fmax_eps]);
        let f_rsqrt_bad = k.m.call(k.b, unary_f32, vec![op25, f_fmax_zero]);
        let f_div_ok = k.m.bin(k.b, Bin::SDiv, f_sat, f_fmax_eps);
        let f_sqrt_ok = k.m.call(k.b, unary_f32, vec![op24, f_clamp_pos]);
        let f_sqrt_bad = k.m.call(k.b, unary_f32, vec![op24, f_unk]);
        let f_fmin10 = k.m.call(k.b, bin_f32, vec![op36, f_unk, f10]);
        let f_exp_ok = k.m.call(k.b, unary_f32, vec![op21, f_fmin10]);
        let f_exp_bad = k.m.call(k.b, unary_f32, vec![op21, f_unk]);
        let f_log_ok = k.m.call(k.b, unary_f32, vec![op23, f_clamp_pos]);
        let f_dot3 = k.m.call(k.b, dot3_fn, vec![op55, f_sat, f_sat, f_sat, f1, f1, f1]);
        let scmp_ret = k.m.call(k.b, scmp_fn, vec![op65, f_unk]);
        let f_scmp = k.m.extract(k.b, scmp_ret, 0);
        let f_one_plus_sat = k.m.bin(k.b, Bin::Add, f1, f_sat);
        let u8_v = k.m.bin(k.b, Bin::And, x, k255);
        let f_ui_tight = k.m.cast(k.b, Cast::UiToFp, u8_v, f32t);

        assert!(k.m.is_provably_finite_f32(f_rsqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_rsqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_div_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_sqrt_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_sqrt_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_exp_ok, 6));
        assert!(!k.m.is_provably_finite_f32(f_exp_bad, 6));
        assert!(k.m.is_provably_finite_f32(f_log_ok, 6));
        assert!(k.m.is_provably_finite_f32(f_dot3, 6));
        assert!(k.m.is_provably_finite_f32(f_scmp, 6));
        assert_eq!(k.m.max_abs_f32(f_ui_tight, 4, &mut Vec::new()), Some(255.0));
        assert!(k.m.is_provably_nonzero_finite_f32(f_clamp_pos));
        assert!(k.m.is_provably_nonzero_finite_f32(f_one_plus_sat));
        assert!(
            !k.m.is_provably_nonzero_finite_f32(f_fmax_eps),
            "unbounded FMax(x, eps) can be +Inf and must not be nonzero-finite"
        );

        // 2. Post-fold legacy_mul cleanup in opt.rs simplify():
        let build_legacy_mul_case = |bits: u32| -> (Module, usize, usize) {
            crate::emit::lower::set_test_host_float_bits(Some(bits));
            let mut k2 = kit();
            let (i32t, f32t) = (k2.m.int(32), k2.m.float());
            let (z0, z1) = (k2.m.i32(0), k2.m.i32(1));
            let a_i = k2.m.call(k2.b, k2.reads, vec![z0, z0]);
            let b_i = k2.m.call(k2.b, k2.reads, vec![z0, z1]);
            let fa = k2.m.cast(k2.b, Cast::Bitcast, a_i, f32t);
            let fb = k2.m.cast(k2.b, Cast::Bitcast, b_i, f32t);

            let unary_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t]);
            k2.m.ptr(unary_f32_ty);
            let unary_f32 =
                k2.m.function("dx.op.unary.f32", unary_f32_ty, Some(Attr::ReadNone), false);
            let bin_f32_ty = k2.m.func_ty(f32t, vec![i32t, f32t, f32t]);
            k2.m.ptr(bin_f32_ty);
            let bin_f32 =
                k2.m.function("dx.op.binary.f32", bin_f32_ty, Some(Attr::ReadNone), false);
            let res_ret_f32 =
                k2.m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let scmp_ty = k2.m.func_ty(res_ret_f32, vec![i32t, f32t]);
            k2.m.ptr(scmp_ty);
            let scmp_fn = k2.m.function(
                "dx.op.sampleCmpLevelZero.f32",
                scmp_ty,
                Some(Attr::ReadOnly),
                false,
            );

            let f0 = k2.m.f32(0.0f32.to_bits());
            let feps = k2.m.f32(1e-6f32.to_bits());
            let f1 = k2.m.f32(1.0f32.to_bits());
            let (op25, op35, op36, op65) =
                (k2.m.i32(25), k2.m.i32(35), k2.m.i32(36), k2.m.i32(65));

            // Half-finite legacy_mul with provably nonzero-finite factor `clamp(fa, 1e-6, 1.0)`:
            let cl_lo = k2.m.call(k2.b, bin_f32, vec![op35, fa, feps]);
            let cl = k2.m.call(k2.b, bin_f32, vec![op36, cl_lo, f1]);
            let m_half = k2.m.bin(k2.b, Bin::Mul, cl, fb);
            let c_half = k2.m.cmp(k2.b, pred::OEQ, cl, f0);
            let sel_half = k2.m.select(k2.b, c_half, f0, m_half);

            // Full legacy_mul with `rsqrt(FMax(fa, 1e-6))` * `sampleCmp`: both finite!
            let rsq = k2.m.call(k2.b, unary_f32, vec![op25, cl_lo]);
            let scmp_r = k2.m.call(k2.b, scmp_fn, vec![op65, fb]);
            let scmp = k2.m.extract(k2.b, scmp_r, 0);
            let m_full = k2.m.bin(k2.b, Bin::Mul, rsq, scmp);
            let c_a = k2.m.cmp(k2.b, pred::OEQ, rsq, f0);
            let c_b = k2.m.cmp(k2.b, pred::OEQ, scmp, f0);
            let c_or = k2.m.bin(k2.b, Bin::Or, c_a, c_b);
            let sel_full = k2.m.select(k2.b, c_or, f0, m_full);

            let out0 = k2.m.cast(k2.b, Cast::Bitcast, sel_half, i32t);
            let out1 = k2.m.cast(k2.b, Cast::Bitcast, sel_full, i32t);
            k2.m.call(k2.b, k2.writes, vec![out0, out1]);
            k2.m.terminate(k2.b, Term::Ret);
            k2.m.optimise(ALL);
            let selects = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Select(..)))
                .count();
            let cmps = k2.m.blocks[k2.b]
                .body
                .iter()
                .filter(|&&id| matches!(k2.m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            k2.m.write();
            (k2.m, selects, cmps)
        };

        // At bits=0: half-finite nonzero-finite folds unconditionally (0 selects for it),
        // while finite*finite (rsqrt * sampleCmp) keeps its 1 select + 2 cmps.
        let (_, sel0, cmp0) = build_legacy_mul_case(0);
        assert_eq!(sel0, 1, "at bits=0, nonzero-finite half-finite folds, finite*finite stays guarded");
        assert_eq!(cmp0, 2);

        // At bits=2 the same: finite factors of unknown sign keep both compares, as
        // `-3 * 0` would be -0 where the select gives +0.0.
        let (_, sel2, cmp2) = build_legacy_mul_case(2);
        assert_eq!(sel2, 1, "at bits=2, finite*finite of unknown sign must stay guarded");
        assert_eq!(cmp2, 2);
        let _ = f_unk2;
    }

    #[test]
    fn s6_simplify_legacy_mul_and_expanded_finiteness_unit() {
        // 1. Positive and negative finiteness / non-negativity checks.
        let mut k = kit();
        let (i32t, f32t) = (k.m.int(32), k.m.float());
        let unary_ty = k.m.func_ty(f32t, vec![i32t, f32t]);
        let unary_f32 = k.m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let ter_ty = k.m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        let ter_f32 = k.m.function("dx.op.tertiary.f32", ter_ty, Some(Attr::ReadNone), false);

        let (z0, z1) = (k.m.i32(0), k.m.i32(1));
        let ri = k.m.call(k.b, k.reads, vec![z0, z0]);
        let rj = k.m.call(k.b, k.reads, vec![z1, z1]);
        let f_unk = k.m.cast(k.b, Cast::Bitcast, ri, f32t);
        let f_si = k.m.cast(k.b, Cast::SiToFp, ri, f32t);
        let f_ui = k.m.cast(k.b, Cast::UiToFp, rj, f32t);

        let op7 = k.m.i32(7); // Saturate
        let op21 = k.m.i32(21); // Exp2
        let op23 = k.m.i32(23); // Log2
        let op25 = k.m.i32(25); // Rsqrt
        let op46 = k.m.i32(46); // FMad
        let sat = k.m.call(k.b, unary_f32, vec![op7, f_unk]);
        let exp_sat = k.m.call(k.b, unary_f32, vec![op21, sat]);
        let exp_unk = k.m.call(k.b, unary_f32, vec![op21, f_unk]);
        let log_sat = k.m.call(k.b, unary_f32, vec![op23, sat]);
        let rsq_unk = k.m.call(k.b, unary_f32, vec![op25, f_unk]);
        let fma_nn = k.m.call(k.b, ter_f32, vec![op46, sat, f_ui, exp_sat]);
        let si_bits = k.m.cast(k.b, Cast::Bitcast, f_si, i32t);
        let k_abs = k.m.i32(0x7FFF_FFFF);
        let k_neg = k.m.i32(0x8000_0000);
        let abs_i = k.m.bin(k.b, Bin::And, si_bits, k_abs);
        let neg_i = k.m.bin(k.b, Bin::Xor, si_bits, k_neg);
        let abs_f = k.m.cast(k.b, Cast::Bitcast, abs_i, f32t);
        let neg_f = k.m.cast(k.b, Cast::Bitcast, neg_i, f32t);

        // `Saturate(-0.0)` can preserve `-0.0` on DXC (#6284), so `is_provably_nonneg_f32`
        // must stay false while `is_provably_finite_f32`, `exp_sat`, and `fma_nn` hold.
        assert!(!k.m.is_provably_nonneg_f32(sat, 6));
        assert!(k.m.is_provably_finite_f32(sat, 6));
        assert!(k.m.is_provably_nonneg_f32(exp_sat, 6));
        assert!(k.m.is_provably_nonneg_f32(fma_nn, 6));
        assert!(k.m.is_provably_nonneg_f32(abs_f, 6));
        assert!(k.m.is_provably_finite_f32(abs_f, 6));
        assert!(k.m.is_provably_finite_f32(neg_f, 6));
        assert!(!k.m.is_provably_nonneg_f32(neg_f, 6));
        // Non-finite / unsafe producers MUST be rejected:
        assert!(!k.m.is_provably_finite_f32(exp_unk, 6));
        assert!(!k.m.is_provably_nonneg_f32(exp_unk, 6));
        assert!(!k.m.is_provably_finite_f32(log_sat, 6));
        assert!(!k.m.is_provably_finite_f32(rsq_unk, 6));
        // Positive subnormal addend in FMad MUST clamp to 0.0 for GPU FTZ safety.
        let f_zero = k.m.f32(0.0f32.to_bits());
        let f_one = k.m.f32(1.0f32.to_bits());
        let f_subnorm = k.m.f32(0x0040_0000); // 2^-127 (positive subnormal)
        let fma_subnorm = k.m.call(k.b, ter_f32, vec![op46, f_zero, f_one, f_subnorm]);
        let mut vis = Vec::new();
        assert_eq!(k.m.min_val_f32(fma_subnorm, 6, &mut vis), Some(0.0));
        assert!(!k.m.is_provably_nonzero_finite_f32(fma_subnorm));

        // 2. Zero-sign-insensitive `legacy_mul` (signed finite -> saturate) eliminates select+cmps;
        //    half-finite `legacy_mul(finite, unk)` -> saturate drops partner cmp (2 -> 1);
        //    zero-sign-sensitive `legacy_mul` -> `fdiv(1.0, lm)` keeps select+2 cmps.
        let count_sel_cmp = |m: &Module, blk: usize| {
            let sel = m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
                .count();
            let cmp = m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            (sel, cmp)
        };

        let run_case = |mode: u8| -> (usize, usize) {
            let mut k2 = kit();
            let (i32t, f32t) = (k2.m.int(32), k2.m.float());
            let unary_ty = k2.m.func_ty(f32t, vec![i32t, f32t]);
            let unary_f32 = k2.m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
            let (z0, z1) = (k2.m.i32(0), k2.m.i32(1));
            let a_i = k2.m.call(k2.b, k2.reads, vec![z0, z0]);
            let b_i = k2.m.call(k2.b, k2.reads, vec![z1, z1]);
            let fa = k2.m.cast(k2.b, Cast::SiToFp, a_i, f32t);
            let fb = match mode {
                1 => k2.m.cast(k2.b, Cast::Bitcast, b_i, f32t), // dynamic unknown (may be Inf/NaN)
                _ => k2.m.cast(k2.b, Cast::SiToFp, b_i, f32t),
            };
            let f0 = k2.m.f32(0);
            let prod = k2.m.bin(k2.b, Bin::Mul, fa, fb);
            let ca = k2.m.cmp(k2.b, pred::OEQ, fa, f0);
            let cb = k2.m.cmp(k2.b, pred::OEQ, fb, f0);
            let or = k2.m.bin(k2.b, Bin::Or, ca, cb);
            let sel = k2.m.select(k2.b, or, f0, prod);
            let out_f = match mode {
                0 | 1 => {
                    let op7 = k2.m.i32(7);
                    k2.m.call(k2.b, unary_f32, vec![op7, sel]) // Saturate absorbs -0.0
                }
                2 => {
                    // Chained into a second legacy_mul whose result IS stored (sensitive):
                    // inner `sel` is still absorbed by outer legacy_mul's `sel == 0` check!
                    let fc = k2.m.f32(3.0f32.to_bits());
                    let p2 = k2.m.bin(k2.b, Bin::Mul, sel, fc);
                    let c2 = k2.m.cmp(k2.b, pred::OEQ, sel, f0);
                    k2.m.select(k2.b, c2, f0, p2)
                }
                3 => {
                    let f1 = k2.m.f32(1.0f32.to_bits());
                    k2.m.bin(k2.b, Bin::SDiv, f1, sel) // 1.0 / sel observes -0.0 -> -Inf!
                }
                4 => k2.m.bin(k2.b, Bin::Mul, sel, sel), // squaring absorbs -0.0: (-0.0)^2 == +0.0
                5 => {
                    // Pure bit-preserving i32 carrier round-trip into an absorbing consumer.
                    let bits = k2.m.cast(k2.b, Cast::Bitcast, sel, i32t);
                    let flag = k2.m.cmp(k2.b, pred::EQ, a_i, z0);
                    let picked = k2.m.select(k2.b, flag, bits, z0);
                    let back = k2.m.cast(k2.b, Cast::Bitcast, picked, f32t);
                    let op7 = k2.m.i32(7);
                    k2.m.call(k2.b, unary_f32, vec![op7, back])
                }
                _ => {
                    // i32 carrier stored directly observes bit 31 (sensitive) -> must keep select+2 cmps.
                    let bits = k2.m.cast(k2.b, Cast::Bitcast, sel, i32t);
                    let flag = k2.m.cmp(k2.b, pred::EQ, a_i, z0);
                    let picked = k2.m.select(k2.b, flag, bits, z0);
                    k2.m.call(k2.b, k2.writes, vec![picked, z0]);
                    k2.m.f32(0)
                }
            };
            let out_i = k2.m.cast(k2.b, Cast::Bitcast, out_f, i32t);
            k2.m.call(k2.b, k2.writes, vec![out_i, z0]);
            k2.m.terminate(k2.b, Term::Ret);
            k2.m.optimise(ALL);
            k2.m.write();
            count_sel_cmp(&k2.m, k2.b)
        };

        assert_eq!(run_case(0), (0, 0), "signed finite -> saturate must eliminate select + both cmps");
        assert_eq!(run_case(1), (1, 1), "half-finite -> saturate must reduce 2 cmps to 1 cmp");
        assert_eq!(run_case(2), (1, 1), "chained legacy_mul absorbs inner zero-sign, leaving only outer select+cmp");
        assert_eq!(run_case(3), (1, 2), "fdiv(1.0, legacy_mul) is zero-sign-sensitive and must keep select+2 cmps");
        assert_eq!(run_case(4), (0, 0), "squaring legacy_mul absorbs -0.0 -> must eliminate select + cmps");
        assert_eq!(run_case(5), (1, 1), "bitcast->select(i32)->bitcast->saturate leaves only the i32 select+icmp");
        assert_eq!(run_case(6), (2, 3), "bitcast->select(i32)->store is zero-sign-sensitive -> keeps legacy_mul select+2 cmps");
    }

    #[test]
    fn s7_shifted_umin_coalescing_and_boundary_safety() {
        let build_and_count = |passes: u32, base_mask: u32, shift_mask: u32, guard_val: u32, deltas: &[u32]| {
            let mut m = Module::default();
            let (void, i1, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
            let ptr_i8 = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1]);
            m.ptr(f_bind_ty);
            let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
            let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
            m.ptr(f_ann_ty);
            let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
            let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
            m.ptr(f_load_ty);
            let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
            let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(f_bin_ty);
            let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);
            let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            m.ptr(f_store_ty);
            let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

            let b = m.new_block();
            let (c0, c4, op_bind, op_ann, op_load, op_store, op_umin) = (
                m.i32(0), m.i32(4), m.i32(217), m.i32(216), m.i32(139), m.i32(140), m.i32(40),
            );
            let (b_false, mask1, mask15, undef) = (m.bool(false), m.i8(1), m.i8(15), m.undef(i32t));
            let (slot_tbl, space, srv_cls, uav_cls, c11, c100b) = (
                m.i32(u32::from(SLOT_TABLES)),
                m.i32(ROOT_CBV_SPACE),
                m.i8(0),
                m.i8(1),
                m.i32(11),
                m.i32(0x100b),
            );
            let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
            let bind_uav = m.aggregate(bind_ty, &[c0, c0, space, uav_cls]);
            let props_srv = m.aggregate(props_ty, &[c11, c0]);
            let props_uav = m.aggregate(props_ty, &[c100b, c0]);
            let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, c0, b_false]);
            let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
            let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c0, b_false]);
            let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_uav]);

            let dyn_r = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask15, c4]);
            let raw_base = m.extract(b, dyn_r, 0);
            let raw_shift = m.extract(b, dyn_r, 1);
            let base = if base_mask == u32::MAX {
                raw_base
            } else {
                let km = m.i32(base_mask);
                m.bin(b, Bin::And, raw_base, km)
            };
            let shift = if shift_mask == u32::MAX {
                raw_shift
            } else {
                let km = m.i32(shift_mask);
                m.bin(b, Bin::And, raw_shift, km)
            };
            let g_val = m.i32(guard_val);

            let mut acc = c0;
            for &d in deltas {
                let kd = m.i32(d);
                let a = if d == 0 { base } else { m.bin(b, Bin::Add, base, kd) };
                let sum = m.bin(b, Bin::Add, a, shift);
                let wrapped = m.cmp(b, pred::IULT, sum, shift);
                let sh = m.select(b, wrapped, a, sum);
                let cl = m.call(b, f_bin, vec![op_umin, sh, g_val]);
                let ld = m.call(b, f_load, vec![op_load, h_tbl, cl, undef, mask1, c4]);
                let ex = m.extract(b, ld, 0);
                acc = m.bin(b, Bin::Add, acc, ex);
            }
            m.call(b, f_store, vec![op_store, h_uav, c0, undef, acc, acc, acc, acc, mask15, c4]);
            m.terminate(b, Term::Ret);
            m.optimise(passes);
            let masks: Vec<u8> = m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                        Some(m.int_k(args[4]).unwrap().1 as u8)
                    }
                    _ => None,
                })
                .collect();
            let cmps = m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
                .count();
            m.write();
            (masks, cmps)
        };

        // 1. Bounded base (<= 0xFFF0) + bounded shift (<= 0xFFF0) + guard 0x7FFF_FFC0:
        //    even with LOADS-only (without FOLD stripping shifted/UMin), safely coalesces 3 loads -> mask=7!
        let (masks_loads, _) = build_and_count(LOADS, 0xFFF0, 0xFFF0, 0x7FFF_FFC0, &[0, 4, 8]);
        assert_eq!(masks_loads, vec![15, 7], "bounded UMin(shifted(base+k, shift)) must coalesce under LOADS");

        // 2. Under ALL, `IULT` no-wrap fold also strips all 3 redundant `shifted()` wrap checks and UMin clamps,
        //    and `narrow_dead_raw_loads` trims the seed `dyn_r` load from mask=15 -> mask=3 (only lanes 0..1 used)!
        let (masks_all, cmps_all) = build_and_count(ALL, 0xFFF0, 0xFFF0, 0x7FFF_FFC0, &[0, 4, 8]);
        assert_eq!(masks_all, vec![3, 7], "bounded loads must coalesce to mask=7 under ALL");
        assert_eq!(cmps_all, 0, "provably non-wrapping shifted() wrap checks must fold away");

        // 3. NEGATIVE (boundary clamp): base <= 0x0FF0, shift <= 0x0000, guard = 0x0FF8:
        //    delta=0 -> max 0x0FF0 <= 0x0FF8, delta=4 -> max 0x0FF4 <= 0x0FF8 (SAFE to coalesce to mask=3),
        //    delta=8 -> max 0x0FF8 <= 0x0FF8 (SAFE to coalesce to mask=7),
        //    delta=12 -> max 0x0FFC > 0x0FF8 (MUST NOT coalesce lane +12 across clamp!).
        let (masks_bnd, _) = build_and_count(LOADS, 0x0FF0, 0, 0x0FF8, &[0, 4, 8, 12]);
        assert_eq!(masks_bnd, vec![15, 7, 1], "lane crossing UMin clamp boundary must NOT coalesce");

        // 4. NEGATIVE (base u32 wraparound): unbounded base + bounded shift -> MUST NOT coalesce!
        let (masks_wrap_b, _) = build_and_count(ALL, u32::MAX, 12, 0x7FFF_FFC0, &[24, 28]);
        assert_eq!(masks_wrap_b, vec![3, 1, 1], "unbounded base that may wrap u32 must NOT coalesce");

        // 5. NEGATIVE (shift u32 wraparound): bounded base + unbounded shift -> MUST NOT coalesce!
        let (masks_wrap_s, _) = build_and_count(ALL, 0xFFF0, u32::MAX, 0x7FFF_FFC0, &[0, 4]);
        assert_eq!(masks_wrap_s, vec![3, 1, 1], "unbounded shift that may wrap u32 must NOT coalesce");
    }

    #[test]
    fn s8_fmad_square_frc_and_layer2_nonhazard_legacy_mul() {
        struct ResetFloatBits(Option<u32>);
        impl Drop for ResetFloatBits {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }

        let count_sel_cmp = |m: &Module, b: usize| -> (usize, usize) {
            let mut sels = 0;
            let mut cmps = 0;
            for &id in &m.blocks[b].body {
                match m.insts[id as usize].op {
                    Op::Select(..) => sels += 1,
                    Op::Cmp(..) => cmps += 1,
                    _ => {}
                }
            }
            (sels, cmps)
        };

        // Helper: build a DXIL-shaped module with real `rawBufferLoad.i32` / `storeOutput.f32` /
        // `rawBufferStore.i32`, `FMad`, `Frc`, `Rsqrt`, `Log`, and `fdiv`.
        let run_case = |bits: u32, mode: u32| -> (usize, usize) {
            let _reset = ResetFloatBits(crate::emit::lower::set_test_host_float_bits(Some(bits)));
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let ptr_i8 = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1]);
            m.ptr(f_bind_ty);
            let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
            let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
            m.ptr(f_ann_ty);
            let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
            let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
            m.ptr(f_load_ty);
            let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
            let f_unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(f_unary_ty);
            let f_unary = m.function("dx.op.unary.f32", f_unary_ty, Some(Attr::ReadNone), false);
            let f_f16_ty = m.func_ty(f32t, vec![i32t, i32t]);
            m.ptr(f_f16_ty);
            let f_f16 = m.function("dx.op.legacyF16ToF32", f_f16_ty, Some(Attr::ReadNone), false);
            let f_tert_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
            m.ptr(f_tert_ty);
            let f_tert = m.function("dx.op.tertiary.f32", f_tert_ty, Some(Attr::ReadNone), false);
            let f_store_out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
            m.ptr(f_store_out_ty);
            let f_store_out = m.function("dx.op.storeOutput.f32", f_store_out_ty, Some(Attr::NoUnwind), false);
            let f_store_raw_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            m.ptr(f_store_raw_ty);
            let f_store_raw = m.function("dx.op.rawBufferStore.i32", f_store_raw_ty, Some(Attr::NoUnwind), false);

            let b = m.new_block();
            let (c0, c4, c16, op_bind, op_ann, op_load, op_store_out, op_store_raw) = (
                m.i32(0), m.i32(4), m.i32(16), m.i32(217), m.i32(216), m.i32(139), m.i32(5), m.i32(140),
            );
            let (b_false, mask15, c0_i8, undef) = (m.bool(false), m.i8(15), m.i8(0), m.undef(i32t));
            let (srv_cls, uav_cls, c11, c100b) = (m.i8(0), m.i8(1), m.i32(11), m.i32(0x100b));
            let bind_srv = m.aggregate(bind_ty, &[c0, c0, c0, srv_cls]);
            let bind_uav = m.aggregate(bind_ty, &[c0, c0, c0, uav_cls]);
            let props_srv = m.aggregate(props_ty, &[c11, c0]);
            let props_uav = m.aggregate(props_ty, &[c100b, c0]);
            let h_srv_raw = m.call(b, f_bind, vec![op_bind, bind_srv, c0, b_false]);
            let h_srv = m.call(b, f_ann, vec![op_ann, h_srv_raw, props_srv]);
            let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c0, b_false]);
            let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_uav]);

            let r = m.call(b, f_load, vec![op_load, h_srv, c0, undef, mask15, c4]);
            let i0 = m.extract(b, r, 0);
            let i1_v = m.extract(b, r, 1);
            let i2_v = m.extract(b, r, 2);
            let f0 = m.cast(b, Cast::Bitcast, i0, f32t);
            let f1 = m.cast(b, Cast::Bitcast, i1_v, f32t);
            let f2 = m.cast(b, Cast::Bitcast, i2_v, f32t);
            let fin0 = m.cast(b, Cast::SiToFp, i0, f32t);
            let fin1 = m.cast(b, Cast::SiToFp, i1_v, f32t);
            let fz = m.f32(0);
            let fone = m.f32(1.0f32.to_bits());
            let fhalf = m.f32(0.5f32.to_bits());
            let op_sat = m.i32(7);
            let op_fmad = m.i32(46);
            let op_frc = m.i32(22);
            let op_rsqrt = m.i32(25);
            let op_log = m.i32(23);
            let op_f16 = m.i32(131);

            let emit_lmul = |m: &mut Module, a: V, bb: V| -> V {
                let prod = m.bin(b, Bin::Mul, a, bb);
                let ca = m.cmp(b, pred::OEQ, a, fz);
                let cb = m.cmp(b, pred::OEQ, bb, fz);
                let either = m.bin(b, Bin::Or, ca, cb);
                m.select(b, either, fz, prod)
            };

            match mode {
                0 => {
                    // Layer 1: `FMad(f2, f2, legacy_mul(fin0, fin1))` -> `fdiv(1.0, sum)` -> raw store.
                    // `f2*f2` is non-negative (never -0.0), so `FMad` absorbs zero-sign on `c`.
                    let lm = emit_lmul(&mut m, fin0, fin1);
                    let sum = m.call(b, f_tert, vec![op_fmad, f2, f2, lm]);
                    let inv = m.bin(b, Bin::SDiv, fone, sum);
                    let bits_out = m.cast(b, Cast::Bitcast, inv, i32t);
                    m.call(b, f_store_raw, vec![op_store_raw, h_uav, c0, undef, bits_out, bits_out, bits_out, bits_out, mask15, c4]);
                }
                1 => {
                    // Layer 1: `Frc(legacy_mul(fin0, fin1))` -> `fcmp ogt 0.5` -> store (absorbed).
                    let lm = emit_lmul(&mut m, fin0, fin1);
                    let fr = m.call(b, f_unary, vec![op_frc, lm]);
                    let gt = m.cmp(b, pred::OGT, fr, fhalf);
                    let zi = m.cast(b, Cast::ZExt, gt, i32t);
                    m.call(b, f_store_raw, vec![op_store_raw, h_uav, c0, undef, zi, zi, zi, zi, mask15, c4]);
                }
                2 => {
                    // Layer 1 NEGATIVE: `Frc(legacy_mul(fin0, fin1))` -> bitcast -> raw store (sensitive!).
                    let lm = emit_lmul(&mut m, fin0, fin1);
                    let fr = m.call(b, f_unary, vec![op_frc, lm]);
                    let bi = m.cast(b, Cast::Bitcast, fr, i32t);
                    m.call(b, f_store_raw, vec![op_store_raw, h_uav, c0, undef, bi, bi, bi, bi, mask15, c4]);
                }
                3 => {
                    // Layer 2: `rawBufferLoad * rawBufferLoad -> Saturate -> storeOutput.f32`:
                    // folds under bits=2 (non-hazard), keeps 2-cmp under bits=0.
                    let lm = emit_lmul(&mut m, f0, f1);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
                4 => {
                    // Layer 2 HAZARD: `rawBufferLoad * rsqrt(f1) -> Saturate -> storeOutput.f32`:
                    // under bits=2, reduces 2-cmp -> 1-cmp (must keep `f0 == 0.0` guard!).
                    let rs = m.call(b, f_unary, vec![op_rsqrt, f1]);
                    let lm = emit_lmul(&mut m, f0, rs);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
                5 => {
                    // Layer 2 HAZARD: `rawBufferLoad * fdiv(1.0, f1) -> Saturate -> storeOutput.f32`:
                    // under bits=2, reduces 2-cmp -> 1-cmp (must keep `f0 == 0.0` guard!).
                    let dv = m.bin(b, Bin::SDiv, fone, f1);
                    let lm = emit_lmul(&mut m, f0, dv);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
                6 => {
                    // Layer 2 HAZARD: `rawBufferLoad * log2(f1) -> Saturate -> storeOutput.f32`:
                    // under bits=2, reduces 2-cmp -> 1-cmp (must keep `f0 == 0.0` guard!).
                    let lg = m.call(b, f_unary, vec![op_log, f1]);
                    let lm = emit_lmul(&mut m, f0, lg);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
                7 => {
                    // Float store without absorber (`storeOutput.f32`) stays zero-sign-sensitive!
                    let lm = emit_lmul(&mut m, f0, f1);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, lm]);
                }
                8 => {
                    // `legacyF16ToF32` unpacked directly from `rawBufferLoad` -> non-hazard under bits=2.
                    let hi16 = m.bin(b, Bin::LShr, i1_v, c16);
                    let h = m.call(b, f_f16, vec![op_f16, hi16]);
                    let lm = emit_lmul(&mut m, f0, h);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
                9 => {
                    // `legacyF16ToF32` of a non-half-word shift (`>> 1`) -> HAZARD!
                    let c1 = m.i32(1);
                    let shifted = m.bin(b, Bin::LShr, i1_v, c1);
                    let h = m.call(b, f_f16, vec![op_f16, shifted]);
                    let lm = emit_lmul(&mut m, f0, h);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
                _ => {
                    // `legacyF16ToF32` of a computed integer (e.g. from `v_rcp_f16`) -> HAZARD!
                    let comp = m.bin(b, Bin::Add, i1_v, i2_v);
                    let h = m.call(b, f_f16, vec![op_f16, comp]);
                    let lm = emit_lmul(&mut m, f0, h);
                    let sat = m.call(b, f_unary, vec![op_sat, lm]);
                    m.call(b, f_store_out, vec![op_store_out, c0, c0, c0_i8, sat]);
                }
            }
            m.terminate(b, Term::Ret);
            m.optimise(ALL);
            m.write();
            count_sel_cmp(&m, b)
        };

        assert_eq!(run_case(0, 0), (0, 0), "FMad(x, x, legacy_mul) absorbs zero-sign on c even with bits=0");
        assert_eq!(run_case(0, 1), (0, 1), "Frc -> fcmp ogt absorbs zero-sign (only the fcmp ogt remains)");
        assert_eq!(run_case(0, 2), (1, 2), "Frc -> bitcast -> rawBufferStore is zero-sign-sensitive");
        // Strictly sound: unverified `rawBufferLoad` / `legacyF16ToF32(load)` may hold HDR ±Inf/NaN,
        // so `legacy_mul` guards MUST be preserved even under `bits=2` (fixing cutscene whiteout).
        assert_eq!(run_case(2, 3), (1, 2), "unverified rawBufferLoad * rawBufferLoad must keep 2-cmp guard");
        assert_eq!(run_case(0, 3), (1, 2), "bits=0: rawBufferLoad * rawBufferLoad keeps 2-cmp guard");
        assert_eq!(run_case(2, 4), (1, 2), "unverified rawBufferLoad * rsqrt must keep 2-cmp guard");
        assert_eq!(run_case(2, 5), (1, 2), "unverified rawBufferLoad * fdiv must keep 2-cmp guard");
        assert_eq!(run_case(2, 6), (1, 2), "unverified rawBufferLoad * log2 must keep 2-cmp guard");
        assert_eq!(run_case(2, 7), (1, 2), "direct float storeOutput stays zero-sign-sensitive");
        assert_eq!(run_case(2, 8), (1, 2), "unverified legacyF16ToF32(rawBufferLoad) may hold f16 ±Inf/NaN");
        assert_eq!(run_case(2, 9), (1, 2), "legacyF16ToF32 of non-half-word shift keeps 2-cmp guard");
        assert_eq!(run_case(2, 10), (1, 2), "legacyF16ToF32 of computed i32 keeps 2-cmp guard");
    }

    #[test]
    fn s9_scaled_t252_offset_coalescing_and_wrap_safety() {
        let build_and_count = |base_mask: u32, deltas_bytes: &[u32]| -> Vec<u8> {
            let mut m = Module::default();
            let (void, i1, i8t, i32t) = (m.void(), m.int(1), m.int(8), m.int(32));
            let ptr_i8 = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1]);
            m.ptr(f_bind_ty);
            let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
            let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
            m.ptr(f_ann_ty);
            let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
            let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
            m.ptr(f_load_ty);
            let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
            let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            m.ptr(f_store_ty);
            let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

            let b = m.new_block();
            let (c0, c2, c4, c5, op_bind, op_ann, op_load, op_store) = (
                m.i32(0), m.i32(2), m.i32(4), m.i32(5), m.i32(217), m.i32(216), m.i32(139), m.i32(140),
            );
            let (b_false, mask1, mask15, undef) = (m.bool(false), m.i8(1), m.i8(15), m.undef(i32t));
            let (slot_tbl, space, srv_cls, uav_cls, c11, c100b) = (
                m.i32(u32::from(SLOT_TABLES)),
                m.i32(ROOT_CBV_SPACE),
                m.i8(0),
                m.i8(1),
                m.i32(11),
                m.i32(0x100b),
            );
            let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
            let bind_uav = m.aggregate(bind_ty, &[c0, c0, space, uav_cls]);
            let props_srv = m.aggregate(props_ty, &[c11, c0]);
            let props_uav = m.aggregate(props_ty, &[c100b, c0]);
            let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, c0, b_false]);
            let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
            let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c0, b_false]);
            let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_uav]);

            let dyn_r = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask15, c4]);
            let raw_base = m.extract(b, dyn_r, 0);
            let base = if base_mask == u32::MAX {
                raw_base
            } else {
                let km = m.i32(base_mask);
                m.bin(b, Bin::And, raw_base, km)
            };

            let mut acc = c0;
            for &d in deltas_bytes {
                let sum = if d == 0 {
                    base
                } else {
                    let kd = m.i32(d);
                    m.bin(b, Bin::Add, base, kd)
                };
                let idx = m.bin(b, Bin::LShr, sum, c5);
                let byte_off = m.bin(b, Bin::Shl, idx, c2);
                let ld = m.call(b, f_load, vec![op_load, h_tbl, byte_off, undef, mask1, c4]);
                let ex = m.extract(b, ld, 0);
                acc = m.bin(b, Bin::Add, acc, ex);
            }
            m.call(b, f_store, vec![op_store, h_uav, c0, undef, acc, acc, acc, acc, mask15, c4]);
            m.terminate(b, Term::Ret);
            m.optimise(LOADS);
            let masks: Vec<u8> = m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                        Some(m.int_k(args[4]).unwrap().1 as u8)
                    }
                    _ => None,
                })
                .collect();
            m.write();
            masks
        };

        // Bounded base (<= 0xFFFF): `((base + 32*m) >> 5) << 2` for m=0..3 cannot wrap u32 -> coalesces!
        assert_eq!(
            build_and_count(0xFFFF, &[0, 32, 64, 96]),
            vec![15, 15],
            "bounded ((base + 32*m) >> 5) << 2 on t252 must coalesce into a single x4 load"
        );
        // Unbounded base: `base + 32*m` may wrap u32 -> MUST NOT coalesce!
        assert_eq!(
            build_and_count(u32::MAX, &[0, 32, 64, 96]),
            vec![15, 1, 1, 1, 1],
            "unbounded ((base + 32*m) >> 5) << 2 that may wrap u32 must NOT coalesce"
        );
    }

    #[test]
    fn s10b_prune_exchange_post_barriers_cfg_safety() {
        // Verify CFG-proven post-barrier pruning on:
        // 0: Acyclic 2 disjoint slots -> deletes both post-barriers
        // 1: Loop with 2 disjoint slots -> deletes both post-barriers (each protected by other's pre-barrier)
        // 2: Self-loop with 1 slot -> MUST KEEP post-barrier (back-edge reaches own store without another barrier)
        // 3: Acyclic 2 exchanges sharing slot 0 -> MUST KEEP first post-barrier, may delete second
        let run_cfg = |mode: u32| -> usize {
            let mut m = Module::default();
            let (void, i1, i32t) = (m.void(), m.int(1), m.int(32));
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let f_bar_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(f_bar_ty);
            let f_bar = m.function("dx.op.barrier", f_bar_ty, Some(Attr::NoUnwind), false);
            let f_tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(f_tid_ty);
            let f_tid = m.function("dx.op.threadId.i32", f_tid_ty, Some(Attr::ReadNone), false);
            let arr_ty = m.array(64, i32t);
            let lds = m.global("tg", arr_ty, 3);
            let (c0, c1, c2, c80, c8, c93) = (m.i32(0), m.i32(1), m.i32(2), m.i32(80), m.i32(8), m.i32(93));

            let emit_ex = |m: &mut Module,
                           bb: usize,
                           slot: usize,
                           stores: &mut Vec<(usize, u32)>,
                           posts: &mut Vec<(Vec<usize>, usize, u32)>| {
                let idx = m.i32(slot as u32);
                let ptr = m.element(bb, lds, idx);
                m.store(bb, ptr, c1);
                let st_id = m.last_body_inst(bb).unwrap();
                stores.push((slot, st_id));
                m.call(bb, f_bar, vec![c80, c8]); // permanent pre-load barrier
                let _ld = m.load(bb, ptr);
                m.call(bb, f_bar, vec![c80, c8]); // candidate post-load barrier
                let pb_id = m.last_body_inst(bb).unwrap();
                posts.push((vec![slot], bb, pb_id));
            };

            let mut stores = Vec::new();
            let mut posts = Vec::new();
            let b0 = m.new_block();
            let _ = i1;
            match mode {
                0 => {
                    emit_ex(&mut m, b0, 0, &mut stores, &mut posts);
                    emit_ex(&mut m, b0, 1, &mut stores, &mut posts);
                    m.terminate(b0, Term::Ret);
                }
                1 => {
                    let b1 = m.new_block();
                    let b2 = m.new_block();
                    m.terminate(b0, Term::Br(b1));
                    emit_ex(&mut m, b1, 0, &mut stores, &mut posts);
                    emit_ex(&mut m, b1, 1, &mut stores, &mut posts);
                    let tid = m.call(b1, f_tid, vec![c93, c0]);
                    let cond = m.cmp(b1, pred::EQ, tid, c2);
                    m.terminate(b1, Term::CondBr(cond, b1, b2));
                    m.terminate(b2, Term::Ret);
                }
                2 => {
                    let b1 = m.new_block();
                    let b2 = m.new_block();
                    m.terminate(b0, Term::Br(b1));
                    emit_ex(&mut m, b1, 0, &mut stores, &mut posts);
                    let tid = m.call(b1, f_tid, vec![c93, c0]);
                    let cond = m.cmp(b1, pred::EQ, tid, c2);
                    m.terminate(b1, Term::CondBr(cond, b1, b2));
                    m.terminate(b2, Term::Ret);
                }
                _ => {
                    emit_ex(&mut m, b0, 0, &mut stores, &mut posts);
                    emit_ex(&mut m, b0, 0, &mut stores, &mut posts);
                    m.terminate(b0, Term::Ret);
                }
            }
            m.prune_exchange_post_barriers(&stores, &posts);
            m.write();
            m.blocks
                .iter()
                .flat_map(|blk| blk.body.iter())
                .filter(|&&id| {
                    matches!(
                        &m.insts[id as usize].op,
                        Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"
                    )
                })
                .count()
        };

        assert_eq!(run_cfg(0), 2, "acyclic 2 disjoint slots: only 2 pre-barriers remain");
        assert_eq!(run_cfg(1), 2, "loop with 2 disjoint slots: only 2 pre-barriers remain");
        assert_eq!(run_cfg(2), 2, "self-loop with 1 slot: must KEEP its post-barrier (1 pre + 1 post)");
        assert_eq!(run_cfg(3), 3, "shared slot 0 reused twice: must KEEP first post-barrier, prune second");
    }

    #[test]
    fn p5b_t252_lca_hoist_licm_and_host_table_coalesce() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);
        let f_tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_tid_ty);
        let f_tid = m.function("dx.op.threadId.i32", f_tid_ty, Some(Attr::ReadNone), false);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let (c0, c1, c2, c4, c5, c11) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(5), m.i32(11));
        let (c93, c40, c139, c140, c216, c217, c218) =
            (m.i32(93), m.i32(40), m.i32(139), m.i32(140), m.i32(216), m.i32(217), m.i32(218));
        let (b_false, undef, mask1) = (m.bool(false), m.undef(i32t), m.i8(1));
        let space = m.i32(ROOT_CBV_SPACE);
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props_srv = m.aggregate(props_ty, &[c11, c0]);
        let h_tbl_raw = m.call(b_entry, f_bind, vec![c217, bind_tbl, slot_tbl, b_false]);
        let h_tbl = m.call(b_entry, f_ann, vec![c216, h_tbl_raw, props_srv]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![c217, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![c216, h_uav_raw, props_srv]);

        // Root table base in entry (`(addr >> 5) << 2`) plus k_val == 0 load before a store.
        let tid = m.call(b_entry, f_tid, vec![c93, c0]);
        let addr_sh = m.bin(b_entry, Bin::LShr, tid, c5);
        let base_byte = m.bin(b_entry, Bin::Shl, addr_sh, c2);
        let t0_r = m.call(b_entry, f_load, vec![c139, h_tbl, base_byte, undef, mask1, c4]);
        let t0_w = m.extract(b_entry, t0_r, 0);
        // Intervening store should NOT block HostTable coalescing with hoisted `+4` load!
        m.call(b_entry, f_store, vec![c140, h_uav, c0, undef, t0_w, undef, undef, undef, mask1, c4]);
        let cond = m.cmp(b_entry, pred::NE, tid, c0);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Sibling blocks both load identical `t252[base_byte + 4]` + `UMin(999999)` + heap handle!
        let vlim = m.i32(999_999);
        let emit_dup = |m: &mut Module, blk: usize| -> V {
            let off4 = m.bin(blk, Bin::Add, base_byte, c4);
            let r = m.call(blk, f_load, vec![c139, h_tbl, off4, undef, mask1, c4]);
            let slot = m.extract(blk, r, 0);
            let clamped = m.call(blk, f_bin, vec![c40, slot, vlim]);
            let hh = m.call(blk, f_heap, vec![c218, clamped, b_false, b_false]);
            let ah = m.call(blk, f_ann, vec![c216, hh, props_srv]);
            let dl = m.call(blk, f_load, vec![c139, ah, c0, undef, mask1, c4]);
            m.extract(blk, dl, 0)
        };
        let v_then = emit_dup(&mut m, b_then);
        m.terminate(b_then, Term::Br(b_loop));
        let v_else = emit_dup(&mut m, b_else);
        m.terminate(b_else, Term::Br(b_loop));

        // Loop with a loop-invariant `t252[base_byte + 8]` load -> must hoist out of loop AND coalesce!
        let phi_acc = m.phi(b_loop, i32t);
        let phi_i = m.phi(b_loop, i32t);
        let c8 = m.i32(8);
        let off8 = m.bin(b_loop, Bin::Add, base_byte, c8);
        let r8 = m.call(b_loop, f_load, vec![c139, h_tbl, off8, undef, mask1, c4]);
        let w8 = m.extract(b_loop, r8, 0);
        let next_acc = m.bin(b_loop, Bin::Add, phi_acc, w8);
        let next_i = m.bin(b_loop, Bin::Add, phi_i, c1);
        let c4_lim = m.i32(4);
        let more = m.cmp(b_loop, pred::IULT, next_i, c4_lim);
        m.terminate(b_loop, Term::CondBr(more, b_loop, b_exit));
        let entry_v = m.phi(b_loop, i32t);
        m.set_phi(entry_v, vec![(v_then, b_then), (v_else, b_else), (entry_v, b_loop)]);
        m.set_phi(phi_acc, vec![(v_then, b_then), (v_else, b_else), (next_acc, b_loop)]);
        m.set_phi(phi_i, vec![(c0, b_then), (c0, b_else), (next_i, b_loop)]);

        let out_v = m.bin(b_exit, Bin::Add, next_acc, entry_v);
        m.call(b_exit, f_store, vec![c140, h_uav, c4, undef, out_v, undef, undef, undef, mask1, c4]);
        m.terminate(b_exit, Term::Ret);

        m.optimise(ALL);
        m.write();

        // Both duplicate `+4` loads and loop-invariant `+8` load hoist to entry and coalesce
        // with `k_val == 0` into a SINGLE `mask = 7` `t252` load, and `createHandleFromHeap`
        // deduplicates to 1!
        let m_ref = &m;
        let tbl_loads: Vec<(usize, u8)> = m_ref
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, blk)| {
                blk.body.iter().filter_map(move |&id| match &m_ref.insts[id as usize].op {
                    Op::Call(f, args)
                        if m_ref.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"
                            && args[1] == h_tbl =>
                    {
                        Some((b, m_ref.int_k(args[4]).unwrap().1 as u8))
                    }
                    _ => None,
                })
            })
            .collect();
        assert_eq!(
            tbl_loads,
            vec![(b_entry, 7)],
            "t252 loads (+0, dup +4, loop +8) must hoist to entry and coalesce into 1 mask=7 load: {tbl_loads:?}"
        );
        let heap_handles = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.createHandleFromHeap"
                )
            })
            .count();
        assert_eq!(heap_handles, 1, "sibling createHandleFromHeap must hoist and deduplicate to 1");
    }

    #[test]
    fn p5b_legacy_mul_four_sound_fixes() {
        let prev_nv = crate::emit::lower::TEST_HOST_NVIDIA.replace(Some(true));
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_f32, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.f32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_load_in_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_in_ty);
        let f_load_in = m.function("dx.op.loadInput.i32", f_load_in_ty, Some(Attr::ReadNone), false);
        let f_f16_ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(f_f16_ty);
        let f_f16 = m.function("dx.op.legacyF16ToF32", f_f16_ty, Some(Attr::ReadNone), false);
        let f_unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(f_unary_ty);
        let f_unary = m.function("dx.op.unary.f32", f_unary_ty, Some(Attr::ReadNone), false);
        let f_binf_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(f_binf_ty);
        let f_binf = m.function("dx.op.binary.f32", f_binf_ty, Some(Attr::ReadNone), false);
        let f_tert_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        m.ptr(f_tert_ty);
        let f_tert = m.function("dx.op.tertiary.f32", f_tert_ty, Some(Attr::ReadNone), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.f32", f_store_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (c0, c1, c4, c11, c16) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(16));
        let (op6, op21, op24, op25, op35, op36, op46, op131, op139, op140, op216, op217) = (
            m.i32(6),
            m.i32(21),
            m.i32(24),
            m.i32(25),
            m.i32(35),
            m.i32(36),
            m.i32(46),
            m.i32(131),
            m.i32(139),
            m.i32(140),
            m.i32(216),
            m.i32(217),
        );
        let (i8_0, i8_1, kffff) = (m.i8(0), m.i8(1), m.i32(0xFFFF));
        let (b_false, undef, mask15, mask1) = (m.bool(false), m.undef(i32t), m.i8(15), m.i8(1));
        let bind_s = m.aggregate(bind_ty, &[c0, c0, c0, i8_0]);
        let bind_u = m.aggregate(bind_ty, &[c1, c1, c0, i8_1]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_srv_raw = m.call(b, f_bind, vec![op217, bind_s, c0, b_false]);
        let h_srv = m.call(b, f_ann, vec![op216, h_srv_raw, props]);
        let h_uav_raw = m.call(b, f_bind, vec![op217, bind_u, c1, b_false]);
        let h_uav = m.call(b, f_ann, vec![op216, h_uav_raw, props]);
        let r0 = m.call(b, f_load, vec![op139, h_srv, c0, undef, mask15, c4]);
        let x = m.extract(b, r0, 0);
        let y = m.extract(b, r0, 1);
        let z = m.extract(b, r0, 2);
        let w = m.extract(b, r0, 3);
        let r1 = m.call(b, f_load, vec![op139, h_srv, c16, undef, mask15, c4]);
        let cb_lo = m.extract(b, r1, 0);
        let cb_hi = m.extract(b, r1, 1);

        let f0 = m.f32(0.0f32.to_bits());
        let f1 = m.f32(1.0f32.to_bits());
        let f_eps = m.f32(1e-4f32.to_bits());
        let emit_lm = |m: &mut Module, a: V, bb: V| -> V {
            let prod = m.bin(b, Bin::Mul, a, bb);
            let za = m.cmp(b, pred::OEQ, a, f0);
            let zb = m.cmp(b, pred::OEQ, bb, f0);
            let any_z = m.bin(b, Bin::Or, za, zb);
            m.select(b, any_z, f0, prod)
        };

        // Fix 1: Sqrt(FMad(x, x, y*y)) and Sqrt(FMax(1e-4, x)) -> non-hazard; Sqrt(x) -> STAYS hazard.
        let yy = m.bin(b, Bin::Mul, y, y);
        let len_sq = m.call(b, f_tert, vec![op46, x, x, yy]);
        let sq_ok1 = m.call(b, f_unary, vec![op24, len_sq]);
        let fmax_pos = m.call(b, f_binf, vec![op35, f_eps, x]);
        let sq_ok2 = m.call(b, f_unary, vec![op24, fmax_pos]);
        let sq_bad = m.call(b, f_unary, vec![op24, x]);
        let lm_fix1_a = emit_lm(&mut m, sq_ok1, w);
        let lm_fix1_b = emit_lm(&mut m, sq_ok2, w);
        let lm_fix1_keep = emit_lm(&mut m, sq_bad, w);

        // Fix 2: Normalization `legacy_mul(x, Rsqrt(FMad(x, x, FMad(y, y, z*z))))` stays guarded,
        // while downstream `legacy_mul(norm_x, w)` folds!
        let zz = m.bin(b, Bin::Mul, z, z);
        let yz = m.call(b, f_tert, vec![op46, y, y, zz]);
        let s3 = m.call(b, f_tert, vec![op46, x, x, yz]);
        let rsq = m.call(b, f_unary, vec![op25, s3]);
        let norm_x = emit_lm(&mut m, x, rsq);
        let lm_fix2_down = emit_lm(&mut m, norm_x, w);

        // Fix 3: Direct scalar `dx.op.loadInput.i32` -> `legacyF16ToF32` -> non-hazard!
        let packed_in = m.call(b, f_load_in, vec![c4, c0, c0, i8_0, undef]);
        let lo16 = m.bin(b, Bin::And, packed_in, kffff);
        let half_in = m.call(b, f_f16, vec![op131, lo16]);
        let lm_fix3 = emit_lm(&mut m, half_in, w);

        // Fix 5: `fdiv(1.0, 1.0 + x*x)`, `fdiv(1.0, Exp(FAbs(x)))`, `fdiv(1.0, 1.0 + Exp(x))`,
        // and two-sided `FMin(FMax(rsq, cb_lo), cb_hi)` -> non-hazard; `fdiv(1.0, x)` -> STAYS hazard.
        let xx = m.bin(b, Bin::Mul, x, x);
        let den1 = m.bin(b, Bin::Add, f1, xx);
        let div_ok1 = m.bin(b, Bin::SDiv, f1, den1);
        let abs_x = m.call(b, f_unary, vec![op6, x]);
        let exp_pos = m.call(b, f_unary, vec![op21, abs_x]);
        let div_ok2 = m.bin(b, Bin::SDiv, f1, exp_pos);
        let exp_any = m.call(b, f_unary, vec![op21, x]);
        let den_sig = m.bin(b, Bin::Add, f1, exp_any);
        let div_ok3 = m.bin(b, Bin::SDiv, f1, den_sig);
        let div_bad = m.bin(b, Bin::SDiv, f1, x);
        let cl_lo = m.call(b, f_binf, vec![op35, rsq, cb_lo]);
        let cl_both = m.call(b, f_binf, vec![op36, cl_lo, cb_hi]);

        let lm_fix5_1 = emit_lm(&mut m, div_ok1, w);
        let lm_fix5_2 = emit_lm(&mut m, div_ok2, w);
        let lm_fix5_3 = emit_lm(&mut m, div_ok3, w);
        let lm_fix5_clamp = emit_lm(&mut m, cl_both, w);
        let lm_fix5_keep = emit_lm(&mut m, div_bad, w);

        // Absorb each LM's zero-sign individually via `+ 1.0` so Layer 1 sensitivity is false
        // for all 10 LMs and Layer 2 (`nv_nonhaz`) hazard tracking is exercised directly.
        let mut sum = f0;
        for v in [
            lm_fix1_a,
            lm_fix1_b,
            lm_fix1_keep,
            lm_fix2_down,
            lm_fix3,
            lm_fix5_1,
            lm_fix5_2,
            lm_fix5_3,
            lm_fix5_clamp,
            lm_fix5_keep,
        ] {
            let absorbed = m.bin(b, Bin::Add, v, f1);
            sum = m.bin(b, Bin::Add, sum, absorbed);
        }
        let u_f = m.undef(f32t);
        m.call(b, f_store, vec![op140, h_uav, c0, undef, sum, u_f, u_f, u_f, mask1, c4]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        crate::emit::lower::TEST_HOST_NVIDIA.set(prev_nv);
        m.write();

        // Strictly sound interval-proven finiteness: unverified `rawBufferLoad` (`x, y, z, w, cb_lo, cb_hi`)
        // and `loadInput.i32` may hold ±Inf/NaN, and FTZ can zero `x*x + y*y + z*z` for tiny finite vectors,
        // so ALL 11 `legacy_mul` selects on unverified/unclamped loads MUST survive!
        let surviving_lm_selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)))
            .count();
        assert_eq!(
            surviving_lm_selects, 11,
            "all 11 unverified-load / FTZ-vulnerable legacy_mul selects must keep their guards"
        );
    }

    #[test]
    fn p6b_legacy_mul_strict_soundness_four_whiteout_cases() {
        struct ResetFloatBits(Option<u32>);
        impl Drop for ResetFloatBits {
            fn drop(&mut self) {
                crate::emit::lower::set_test_host_float_bits(self.0);
            }
        }
        let _reset = ResetFloatBits(crate::emit::lower::set_test_host_float_bits(Some(0b111)));

        let run_pair = |build: &dyn Fn(&mut Module, usize) -> (V, V)| -> (usize, usize) {
            let mut m = Module::default();
            let (void, i1, i8t, i32t, f32t) = (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let ptr_i8 = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);
            let f_unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(f_unary_ty);
            let f_unary = m.function("dx.op.unary.f32", f_unary_ty, Some(Attr::ReadNone), false);
            let f_store_out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
            m.ptr(f_store_out_ty);
            let f_store_out = m.function("dx.op.storeOutput.f32", f_store_out_ty, Some(Attr::NoUnwind), false);
            let _ = (i1, handle_ty);

            let b = m.new_block();
            let (a, bb) = build(&mut m, b);
            let f0 = m.f32(0.0f32.to_bits());
            let prod = m.bin(b, Bin::Mul, a, bb);
            let za = m.cmp(b, pred::OEQ, a, f0);
            let zb = m.cmp(b, pred::OEQ, bb, f0);
            let any_z = m.bin(b, Bin::Or, za, zb);
            let lm = m.select(b, any_z, f0, prod);
            // Zero-sign-absorbing sink (`Saturate -> storeOutput.f32`) isolates finiteness soundness.
            let op_sat = m.i32(7);
            let sat = m.call(b, f_unary, vec![op_sat, lm]);
            let (c0, op5, c0_8) = (m.i32(0), m.i32(5), m.i8(0));
            m.call(b, f_store_out, vec![op5, c0, c0, c0_8, sat]);
            m.terminate(b, Term::Ret);
            m.optimise(ALL);
            m.write();
            let mut sels = 0;
            let mut cmps = 0;
            for &id in &m.blocks[b].body {
                match m.insts[id as usize].op {
                    Op::Select(..) => sels += 1,
                    Op::Cmp(..) => cmps += 1,
                    _ => {}
                }
            }
            (sels, cmps)
        };

        let make_hdr_load = |m: &mut Module, b: usize, fn_name: &str, opcode: u32| -> V {
            let (i8t, i32t, f32t) = (m.int(8), m.int(32), m.float());
            let undef = m.undef(i32t);
            let (op, c0, c0_8) = (m.i32(opcode), m.i32(0), m.i8(0));
            if fn_name == "dx.op.loadInput.f32" {
                let ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
                m.ptr(ty);
                let f = m.function(fn_name, ty, Some(Attr::ReadNone), false);
                return m.call(b, f, vec![op, c0, c0, c0_8, undef]);
            }
            if fn_name == "dx.op.loadInput.f16" {
                let f16t = m.half();
                let ty = m.func_ty(f16t, vec![i32t, i32t, i32t, i8t, i32t]);
                m.ptr(ty);
                let f = m.function(fn_name, ty, Some(Attr::ReadNone), false);
                let h = m.call(b, f, vec![op, c0, c0, c0_8, undef]);
                return m.cast(b, Cast::FpExt, h, f32t);
            }
            let ptr_i8 = m.ptr(i8t);
            let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
            let res_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let ty = m.func_ty(res_ty, vec![i32t, handle_ty, i32t, i32t, i32t, i32t]);
            m.ptr(ty);
            let f = m.function(fn_name, ty, Some(Attr::ReadOnly), false);
            let h = m.undef(handle_ty);
            let r = m.call(b, f, vec![op, h, c0, c0, c0, c0]);
            m.extract(b, r, 0)
        };
        let unary = |m: &mut Module, b: usize, op: u32, x: V| -> V {
            let (i32t, f32t) = (m.int(32), m.float());
            let ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(ty);
            let f = m.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
            let op_v = m.i32(op);
            m.call(b, f, vec![op_v, x])
        };
        let binf = |m: &mut Module, b: usize, op: u32, x: V, y: V| -> V {
            let (i32t, f32t) = (m.int(32), m.float());
            let ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            m.ptr(ty);
            let f = m.function("dx.op.binary.f32", ty, Some(Attr::ReadNone), false);
            let op_v = m.i32(op);
            m.call(b, f, vec![op_v, x, y])
        };
        let load_pair = |m: &mut Module, b: usize| -> (V, V) {
            let (i8t, i32t, f32t) = (m.int(8), m.int(32), m.float());
            let ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
            m.ptr(ty);
            let f = m.function("dx.op.loadInput.f32", ty, Some(Attr::ReadNone), false);
            let (op, c0, c1, c0_8, undef) = (m.i32(4), m.i32(0), m.i32(1), m.i8(0), m.undef(i32t));
            let x = m.call(b, f, vec![op, c0, c0, c0_8, undef]);
            let y = m.call(b, f, vec![op, c1, c0, c0_8, undef]);
            (x, y)
        };

        // Bug 1: HDR resource loads (`textureLoad`, `sample`, `loadInput.f32`, `fpext(loadInput.f16)`)
        // may hold ±Inf/NaN, so multiplying with a finite weight `Saturate(w)` MUST keep `w == 0.0` guard!
        for (label, fname, opcode) in [
            ("textureLoad.f32", "dx.op.textureLoad.f32", 66),
            ("sample.f32", "dx.op.sample.f32", 60),
            ("loadInput.f32", "dx.op.loadInput.f32", 4),
            ("fpext(loadInput.f16)", "dx.op.loadInput.f16", 4),
        ] {
            assert_eq!(
                run_pair(&|m, b| {
                    let hdr = make_hdr_load(m, b, fname, opcode);
                    let (_, w) = load_pair(m, b);
                    let w_fin = unary(m, b, 7, w);
                    (w_fin, hdr)
                }),
                (1, 1),
                "Bug 1 ({label}): finite_weight * HDR_load must keep weight==0.0 guard"
            );
        }
        // Positive counterpart: two-sided clamped HDR load * Saturate(w) IS provably finite -> folds!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let (lo, hi) = (m.f32((-10.0f32).to_bits()), m.f32(10.0f32.to_bits()));
                let cl_lo = binf(m, b, 35, x, lo);
                let clamped = binf(m, b, 36, cl_lo, hi);
                let sat_w = unary(m, b, 7, w);
                (sat_w, clamped)
            }),
            (0, 0),
            "two-sided finite clamp * Saturate must fold"
        );

        // Bug 2: `FMin(Rsqrt(-0.0), 10.0) == -Inf` and `Sqrt(-x) == NaN` MUST stay guarded!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let rsq = unary(m, b, 25, x);
                let f10 = m.f32(10.0f32.to_bits());
                let bad = binf(m, b, 36, rsq, f10);
                let sat_w = unary(m, b, 7, w);
                (sat_w, bad)
            }),
            (1, 1),
            "Bug 2: FMin(Rsqrt(x), 10.0) can be -Inf on x=-0.0 and must keep weight==0.0 guard"
        );
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let bad = unary(m, b, 24, x);
                let sat_w = unary(m, b, 7, w);
                (sat_w, bad)
            }),
            (1, 1),
            "Bug 2: Sqrt(x) on possibly-negative x can be NaN and must keep weight==0.0 guard"
        );
        // Positive counterparts: FMin(FAbs/Exp/Sqrt(x), 10.0) and Rsqrt(FMax(x, 1e-4)) ARE finite!
        for (label, op) in [("FAbs", 6), ("Exp", 21), ("Sqrt", 24)] {
            assert_eq!(
                run_pair(&|m, b| {
                    let (x, w) = load_pair(m, b);
                    let f10 = m.f32(10.0f32.to_bits());
                    let u = unary(m, b, op, x);
                    let ok = binf(m, b, 36, u, f10);
                    let sat_w = unary(m, b, 7, w);
                    (sat_w, ok)
                }),
                (0, 0),
                "FMin({label}(x), 10.0) is never -Inf/NaN/+Inf and must fold"
            );
        }
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let eps = m.f32(1e-4f32.to_bits());
                let pos = binf(m, b, 35, x, eps);
                let ok = unary(m, b, 25, pos);
                let sat_w = unary(m, b, 7, w);
                (sat_w, ok)
            }),
            (0, 0),
            "Rsqrt(FMax(x, 1e-4)) is strictly finite and must fold"
        );

        // Bug 3: FTZ-vulnerable normalization `legacy_mul(v_i, Rsqrt(v_i * v_i))` WITHOUT `+ eps`:
        // for tiny finite `0 < |v_i| < 1.084e-19`, `v_i*v_i` flushes to 0 -> `Rsqrt(0)=+Inf` ->
        // `legacy_mul(v_i, +Inf) = ±Inf`, so downstream `legacy_mul(norm, w)` MUST keep guard!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let (lo, hi) = (m.f32((-1.0f32).to_bits()), m.f32(1.0f32.to_bits()));
                let vx_lo = binf(m, b, 35, x, lo);
                let vx = binf(m, b, 36, vx_lo, hi); // finite in [-1, 1]
                let s = m.bin(b, Bin::Mul, vx, vx); // can FTZ to 0.0 for tiny nonzero vx!
                let rsq = unary(m, b, 25, s);
                let f0 = m.f32(0.0f32.to_bits());
                let prod = m.bin(b, Bin::Mul, vx, rsq);
                let zv = m.cmp(b, pred::OEQ, vx, f0);
                let zr = m.cmp(b, pred::OEQ, rsq, f0);
                let z = m.bin(b, Bin::Or, zv, zr);
                let norm = m.select(b, z, f0, prod);
                let sat_w = unary(m, b, 7, w);
                (sat_w, norm)
            }),
            (2, 2),
            "Bug 3: FTZ-vulnerable norm without positive floor must keep both norm and downstream guards"
        );
        // Positive counterpart: WITH `FMax(vx*vx, 1e-6)`, FTZ zeroing is impossible -> both fold!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let (lo, hi) = (m.f32((-1.0f32).to_bits()), m.f32(1.0f32.to_bits()));
                let vx_lo = binf(m, b, 35, x, lo);
                let vx = binf(m, b, 36, vx_lo, hi);
                let eps = m.f32(1e-6f32.to_bits());
                let sq = m.bin(b, Bin::Mul, vx, vx);
                let s = binf(m, b, 35, sq, eps);
                let rsq = unary(m, b, 25, s);
                let f0 = m.f32(0.0f32.to_bits());
                let prod = m.bin(b, Bin::Mul, vx, rsq);
                let zv = m.cmp(b, pred::OEQ, vx, f0);
                let zr = m.cmp(b, pred::OEQ, rsq, f0);
                let z = m.bin(b, Bin::Or, zv, zr);
                let norm = m.select(b, z, f0, prod);
                let sat_w = unary(m, b, 7, w);
                (sat_w, norm)
            }),
            (0, 0),
            "Bug 3 positive: norm with FMax(s, 1e-6) floor prevents FTZ +Inf and must fold"
        );

        // Bug 4: `SDiv` FP32 overflow (`1e35 / 1e-10 -> +Inf`) MUST keep weight==0.0 guard!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let neg_big = m.f32((-1e35f32).to_bits());
                let big = m.f32(1e35f32.to_bits());
                let small = m.f32(1e-10f32.to_bits());
                let num_lo = binf(m, b, 35, x, neg_big);
                let num = binf(m, b, 36, num_lo, big);
                let quot = m.bin(b, Bin::SDiv, num, small);
                let sat_w = unary(m, b, 7, w);
                (sat_w, quot)
            }),
            (1, 1),
            "Bug 4: SDiv capable of FP32 overflow (> f32::MAX) must keep weight==0.0 guard"
        );
        // Positive counterpart: `Saturate(x) / FMax(y, 1e-4)` (<= 1e4) is strictly finite -> folds!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let eps = m.f32(1e-4f32.to_bits());
                let sat_x = unary(m, b, 7, x);
                let den = binf(m, b, 35, w, eps);
                let quot = m.bin(b, Bin::SDiv, sat_x, den);
                let sat_w = unary(m, b, 7, w);
                (sat_w, quot)
            }),
            (0, 0),
            "Bug 4 positive: bounded SDiv (<= 1e4) must fold"
        );

        // Extra soundness checks: `Exp(unbounded)`, `FMax(Log(unbounded), -10.0)`, `fptrunc(1e6)`
        // all can produce `+Inf` and MUST keep weight==0.0 guard, while bounded forms fold!
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let sat_w = unary(m, b, 7, w);
                let exp_x = unary(m, b, 21, x);
                (sat_w, exp_x)
            }),
            (1, 1),
            "Exp(unbounded) can overflow to +Inf and must keep guard"
        );
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let f10 = m.f32(10.0f32.to_bits());
                let capped = binf(m, b, 36, x, f10);
                let exp_c = unary(m, b, 21, capped);
                let sat_w = unary(m, b, 7, w);
                (sat_w, exp_c)
            }),
            (0, 0),
            "Exp(FMin(x, 10.0)) is strictly bounded (<= 1024) and must fold"
        );
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let fm10 = m.f32((-10.0f32).to_bits());
                let lg = unary(m, b, 23, x);
                let clamped_lg = binf(m, b, 35, lg, fm10);
                let sat_w = unary(m, b, 7, w);
                (sat_w, clamped_lg)
            }),
            (1, 1),
            "FMax(Log(unbounded), -10.0) can be +Inf on x=+Inf and must keep guard"
        );
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let (f100, fm10) = (m.f32(100.0f32.to_bits()), m.f32((-10.0f32).to_bits()));
                let cap_x = binf(m, b, 36, x, f100);
                let lg = unary(m, b, 23, cap_x);
                let bounded_log = binf(m, b, 35, lg, fm10);
                let sat_w = unary(m, b, 7, w);
                (sat_w, bounded_log)
            }),
            (0, 0),
            "FMax(Log(FMin(x, 100.0)), -10.0) is never +Inf/-Inf/NaN and must fold"
        );
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let f0 = m.f32(0.0f32.to_bits());
                let f1e6 = m.f32(1e6f32.to_bits());
                let cl0 = binf(m, b, 35, x, f0);
                let clamped = binf(m, b, 36, cl0, f1e6);
                let f16t = m.half();
                let f32t = m.float();
                let h = m.cast(b, Cast::FpTrunc, clamped, f16t);
                let back = m.cast(b, Cast::FpExt, h, f32t);
                let sat_w = unary(m, b, 7, w);
                (sat_w, back)
            }),
            (1, 1),
            "fpext(fptrunc([0, 1e6])) can overflow f16 (>65504) to +Inf and must keep guard"
        );
        assert_eq!(
            run_pair(&|m, b| {
                let (x, w) = load_pair(m, b);
                let sat_x = unary(m, b, 7, x);
                let f16t = m.half();
                let f32t = m.float();
                let h = m.cast(b, Cast::FpTrunc, sat_x, f16t);
                let back = m.cast(b, Cast::FpExt, h, f32t);
                let sat_w = unary(m, b, 7, w);
                (sat_w, back)
            }),
            (0, 0),
            "fpext(fptrunc(Saturate(x))) is guaranteed within [0, 1] (finite f16) and must fold"
        );
    }

    #[test]
    fn p5b_retype_float_select_and_resource_load_phi() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_i32, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.f32", f_store_ty, Some(Attr::NoUnwind), false);

        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let (c0, c1, c4, c11, c16) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(16));
        let (op139, op140, op216, op217) = (m.i32(139), m.i32(140), m.i32(216), m.i32(217));
        let (i8_0, i8_1, f1_bits) = (m.i8(0), m.i8(1), m.i32(1.0f32.to_bits()));
        let (b_false, undef, mask15, mask1) = (m.bool(false), m.undef(i32t), m.i8(15), m.i8(1));
        let bind_s = m.aggregate(bind_ty, &[c0, c0, c0, i8_0]);
        let bind_u = m.aggregate(bind_ty, &[c1, c1, c0, i8_1]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_srv_raw = m.call(b0, f_bind, vec![op217, bind_s, c0, b_false]);
        let h_srv = m.call(b0, f_ann, vec![op216, h_srv_raw, props]);
        let h_uav_raw = m.call(b0, f_bind, vec![op217, bind_u, c1, b_false]);
        let h_uav = m.call(b0, f_ann, vec![op216, h_uav_raw, props]);

        // Preheader rawBufferLoad.i32 extract feeds an i32 loop PHI -> i32 select -> bitcast f32!
        let r = m.call(b0, f_load, vec![op139, h_srv, c0, undef, mask15, c4]);
        let init_i = m.extract(b0, r, 0);
        let load1 = m.extract(b0, r, 1);
        let load2 = m.extract(b0, r, 2);
        let cond0 = m.cmp(b0, pred::NE, load1, c0);
        // Standalone `bitcast(select(c, load1, load2))` must stay 1 bitcast (not expand to 2).
        let sel_loads = m.select(b0, cond0, load1, load2);
        let sel_loads_f = m.cast(b0, Cast::Bitcast, sel_loads, f32t);
        m.terminate(b0, Term::Br(b1));

        let phi_v = m.phi(b1, i32t);
        let phi_i = m.phi(b1, i32t);
        let sel_c = m.cmp(b1, pred::EQ, phi_i, c0);
        let sel_i = m.select(b1, sel_c, phi_v, f1_bits);
        let cur_f = m.cast(b1, Cast::Bitcast, sel_i, f32t);
        let next_f = m.bin(b1, Bin::Add, cur_f, sel_loads_f);
        let next_i = m.cast(b1, Cast::Bitcast, next_f, i32t);
        let next_cnt = m.bin(b1, Bin::Add, phi_i, c1);
        let more = m.cmp(b1, pred::IULT, next_cnt, c16);
        m.terminate(b1, Term::CondBr(more, b1, b2));
        m.set_phi(phi_v, vec![(init_i, b0), (next_i, b1)]);
        m.set_phi(phi_i, vec![(c0, b0), (next_cnt, b1)]);

        let u_f = m.undef(f32t);
        m.call(b2, f_store, vec![op140, h_uav, c0, undef, next_f, u_f, u_f, u_f, mask1, c4]);
        m.terminate(b2, Term::Ret);

        m.optimise(ALL);
        m.write();

        // Loop body (`b1`) must have ZERO bitcasts (both `phi_v` and `sel_i` retyped to f32!).
        let loop_bitcasts = m.blocks[b1]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(loop_bitcasts, 0, "loop body must have 0 bitcasts after phi+select retype");
        // Entry block (`b0`) has exactly 2 bitcasts: 1 for `init_i -> f32` and 1 for `sel_loads_f`
        // (standalone select of two loads stays 1 bitcast instead of bloating to 2).
        let entry_bitcasts = m.blocks[b0]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(entry_bitcasts, 2, "entry must have exactly 2 bitcasts (init_i + sel_loads)");
    }

    #[test]
    fn p5b_discard_and_is_helper_lane_dedup() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_disc_ty = m.func_ty(void, vec![i32t, i1t]);
        m.ptr(f_disc_ty);
        let f_disc = m.function("dx.op.discard", f_disc_ty, Some(Attr::NoUnwind), false);
        let f_help_ty = m.func_ty(i1t, vec![i32t]);
        m.ptr(f_help_ty);
        let f_help = m.function("dx.op.isHelperLane.i1", f_help_ty, Some(Attr::ReadOnly), false);
        let f_load_in_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_in_ty);
        let f_load_in = m.function("dx.op.loadInput.i32", f_load_in_ty, Some(Attr::ReadNone), false);

        let b0 = m.new_block();
        let b1 = m.new_block();
        let b2 = m.new_block();
        let b3 = m.new_block();

        let (c0, c1, c4, c11, c82, c221) = (m.i32(0), m.i32(1), m.i32(4), m.i32(11), m.i32(82), m.i32(221));
        let (op140, op216, op217) = (m.i32(140), m.i32(216), m.i32(217));
        let (i8_0, i8_1) = (m.i8(0), m.i8(1));
        let (b_false, undef, mask1) = (m.bool(false), m.undef(i32t), m.i8(1));
        let bind_u = m.aggregate(bind_ty, &[c1, c1, c0, i8_1]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_uav_raw = m.call(b0, f_bind, vec![op217, bind_u, c1, b_false]);
        let h_uav = m.call(b0, f_ann, vec![op216, h_uav_raw, props]);
        let inp = m.call(b0, f_load_in, vec![c4, c0, c0, i8_0, undef]);
        let cond = m.cmp(b0, pred::NE, inp, c0);
        let kill = m.cmp(b0, pred::EQ, inp, c1);
        m.terminate(b0, Term::CondBr(cond, b1, b2));

        // Sibling blocks before any discard each call `isHelperLane.i1()` -> must hoist & dedup to 1!
        let h1 = m.call(b1, f_help, vec![c221]);
        let h1z = m.cast(b1, Cast::ZExt, h1, i32t);
        m.terminate(b1, Term::Br(b3));
        let h2 = m.call(b2, f_help, vec![c221]);
        let h2z = m.cast(b2, Cast::ZExt, h2, i32t);
        m.terminate(b2, Term::Br(b3));

        let pre_h = m.phi(b3, i32t);
        m.set_phi(pre_h, vec![(h1z, b1), (h2z, b2)]);
        // 3rd pre-discard `isHelperLane` in join + `discard(false)` + 3x duplicate `discard(kill)`!
        let h3 = m.call(b3, f_help, vec![c221]);
        let h3z = m.cast(b3, Cast::ZExt, h3, i32t);
        m.call(b3, f_disc, vec![c82, b_false]);
        m.call(b3, f_disc, vec![c82, kill]);
        m.call(b3, f_disc, vec![c82, kill]);
        m.call(b3, f_disc, vec![c82, kill]);
        // Two post-discard `isHelperLane` calls with an intervening store (no discard between):
        // must NOT merge with pre-discard `h1`, MUST merge with each other into 1 post-discard call!
        let post1 = m.call(b3, f_help, vec![c221]);
        let p1z = m.cast(b3, Cast::ZExt, post1, i32t);
        let s0 = m.bin(b3, Bin::Add, pre_h, h3z);
        let s1 = m.bin(b3, Bin::Add, s0, p1z);
        m.call(b3, f_store, vec![op140, h_uav, c0, undef, s1, undef, undef, undef, mask1, c4]);
        let post2 = m.call(b3, f_help, vec![c221]);
        let p2z = m.cast(b3, Cast::ZExt, post2, i32t);
        m.call(b3, f_store, vec![op140, h_uav, c4, undef, p2z, undef, undef, undef, mask1, c4]);
        m.terminate(b3, Term::Ret);

        m.optimise(ALL);
        m.write();

        let discards = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.discard"
                )
            })
            .count();
        assert_eq!(discards, 1, "discard(false) and duplicate discard(kill) must fold to 1");
        let helpers = m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.isHelperLane.i1"
                )
            })
            .count();
        assert_eq!(
            helpers, 2,
            "all 3 pre-discard isHelperLane calls must merge to 1, and both post-discard calls must merge to 1 (2 total)"
        );
    }

    #[test]
    fn licm_hoists_t252_handle_cbuffer_and_pure_from_header_into_preheader() {
        for split_cond_preheader in [false, true] {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.user_data = 4;
            let b_entry = s.entry;
            let b_pre = s.m.new_block();
            let b_hdr = s.m.new_block();
            let b_exit = s.m.new_block();

            let h_cbv = s.user_data_handle();
            let h_uav = s.root_uav_handle(0);
            let undef = s.m.undef(s.t.i32);
            let c0 = s.m.i32(0);
            let c1 = s.m.i32(1);
            let c4 = s.m.i32(4);
            let c16 = s.m.i32(16);
            let lim = s.m.i32(8);
            let mask15 = s.m.i8(15);

            let cbuf_ret = s.m.named_struct("dx.types.CBufRet.i32", vec![s.t.i32; 4]);
            let cb0 = s.op(
                b_entry,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                cbuf_ret,
                59,
                &[h_cbv, c0],
            );
            let n_iters = s.m.extract(b_entry, cb0, 0);
            let enter = s.m.cmp(b_entry, pred::NE, n_iters, c0);
            let phi_pred = if split_cond_preheader {
                s.m.terminate(b_entry, Term::CondBr(enter, b_hdr, b_exit));
                s.m.terminate(b_pre, Term::Ret);
                b_entry
            } else {
                s.m.terminate(b_entry, Term::CondBr(enter, b_pre, b_exit));
                s.m.terminate(b_pre, Term::Br(b_hdr));
                b_pre
            };

            let phi_i = s.m.phi(b_hdr, s.t.i32);
            let phi_acc = s.m.phi(b_hdr, s.t.i32);

            let h_t252 = s.root_srv_handle(SLOT_TABLES);
            let t252_res = s.raw_buffer_load_i32(b_hdr, h_t252, c16, 1, 4, true);
            let slot = s.m.extract(b_hdr, t252_res, 0);
            let clamped_slot = s.op(b_hdr, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[slot, lim]);
            let b_false = s.m.bool(false);
            let h_raw = s.op(
                b_hdr,
                "createHandleFromHeap",
                Attr::ReadNone,
                s.t.handle,
                218,
                &[clamped_slot, b_false, b_false],
            );
            let h_view = s.annotate(b_hdr, h_raw, 11, 0);
            s.flags |= crate::emit::shader::flags::RESOURCE_HEAP | crate::emit::shader::flags::RAW_BUFFERS;

            let base_off = s.m.bin(b_hdr, Bin::Add, n_iters, c4);
            let step_off = s.m.bin(b_hdr, Bin::Shl, phi_i, c4);
            let load_off = s.m.bin(b_hdr, Bin::Add, base_off, step_off);
            let data_res = s.raw_buffer_load_i32(b_hdr, h_view, load_off, 1, 4, false);
            let data = s.m.extract(b_hdr, data_res, 0);
            let next_acc = s.m.bin(b_hdr, Bin::Add, phi_acc, data);
            let next_i = s.m.bin(b_hdr, Bin::Add, phi_i, c1);
            let more = s.m.cmp(b_hdr, pred::IULT, next_i, n_iters);
            s.m.terminate(b_hdr, Term::CondBr(more, b_hdr, b_exit));

            s.m.set_phi(phi_i, vec![(c0, phi_pred), (next_i, b_hdr)]);
            s.m.set_phi(phi_acc, vec![(c0, phi_pred), (next_acc, b_hdr)]);

            let exit_acc = s.m.phi(b_exit, s.t.i32);
            s.m.set_phi(exit_acc, vec![(c0, b_entry), (next_acc, b_hdr)]);
            s.op(
                b_exit,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, c0, undef, exit_acc, exit_acc, exit_acc, exit_acc, mask15, c4],
            );
            s.m.terminate(b_exit, Term::Ret);

            s.m.optimise(ALL);

            let is_fn_in_blk = |m: &Module, blk: usize, needle: &str| {
                m.blocks[blk].body.iter().any(|&id| {
                    matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == needle)
                })
            };
            let count_raw_loads = |m: &Module, blk: usize| {
                m.blocks[blk]
                    .body
                    .iter()
                    .filter(|&&id| {
                        matches!(
                            m.insts[id as usize].op,
                            Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"
                        )
                    })
                    .count()
            };

            assert!(
                !is_fn_in_blk(&s.m, b_hdr, "dx.op.createHandleFromHeap"),
                "split={split_cond_preheader}: uniform createHandleFromHeap must hoist out of header"
            );
            assert!(
                !is_fn_in_blk(&s.m, b_hdr, "dx.op.annotateHandle"),
                "split={split_cond_preheader}: annotateHandle must hoist out of header"
            );
            assert_eq!(
                count_raw_loads(&s.m, b_hdr),
                1,
                "split={split_cond_preheader}: only loop-variant rawBufferLoad should stay in header"
            );

            let b1 = s.m.write();
            s.m.optimise(ALL);
            let b2 = s.m.write();
            assert_eq!(b1, b2, "split={split_cond_preheader}: LICM + optimise(ALL) must be idempotent");

            let mut dxil = s.finish();
            if let Ok(mut v) = crate::emit::validator::Validator::load(None) {
                v.validate(&mut dxil)
                    .unwrap_or_else(|e| panic!("split={split_cond_preheader}: DXIL validation failed: {e}"));
            }
        }
    }

    #[test]
    fn licm_never_hoists_conditional_loads_nonuniform_handles_or_past_discard() {
        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let f_disc_ty = m.func_ty(void, vec![i32t, i1t]);
        m.ptr(f_disc_ty);
        let f_disc = m.function("dx.op.discard", f_disc_ty, Some(Attr::NoUnwind), false);

        let b_pre = m.new_block();
        let b_hdr = m.new_block();
        let b_exit = m.new_block();

        let (c0, c1, c4, c8, c11, c16) =
            (m.i32(0), m.i32(1), m.i32(4), m.i32(8), m.i32(11), m.i32(16));
        let (op_bind, op_heap, op_ann, op_load, op_store, op_disc) =
            (m.i32(217), m.i32(218), m.i32(216), m.i32(139), m.i32(140), m.i32(82));
        let (b_false, b_true, undef, mask1, mask15) =
            (m.bool(false), m.bool(true), m.undef(i32t), m.i8(1), m.i8(15));
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let (srv_cls, uav_cls) = (m.i8(0), m.i8(1));
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c0, c0, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);

        let h_tbl_raw = m.call(b_pre, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_tbl = m.call(b_pre, f_ann, vec![op_ann, h_tbl_raw, props]);
        let h_uav_raw = m.call(b_pre, f_bind, vec![op_bind, bind_uav, c0, b_false]);
        let h_uav = m.call(b_pre, f_ann, vec![op_ann, h_uav_raw, props]);
        let r_init = m.call(b_pre, f_load, vec![op_load, h_tbl, c0, undef, mask1, c4]);
        let idx = m.extract(b_pre, r_init, 0);
        m.terminate(b_pre, Term::Br(b_hdr));

        let phi_i = m.phi(b_hdr, i32t);
        let phi_acc = m.phi(b_hdr, i32t);
        let h_nu_raw = m.call(b_hdr, f_heap, vec![op_heap, idx, b_false, b_true]);
        let h_nu = m.call(b_hdr, f_ann, vec![op_ann, h_nu_raw, props]);
        let r_nu = m.call(b_hdr, f_load, vec![op_load, h_nu, phi_i, undef, mask1, c4]);
        let v_nu = m.extract(b_hdr, r_nu, 0);
        let kill = m.cmp(b_hdr, pred::EQ, v_nu, c0);
        m.call(b_hdr, f_disc, vec![op_disc, kill]);
        let r_after = m.call(b_hdr, f_load, vec![op_load, h_tbl, c16, undef, mask1, c4]);
        let v_after = m.extract(b_hdr, r_after, 0);
        let sum = m.bin(b_hdr, Bin::Add, v_nu, v_after);
        let next_acc = m.bin(b_hdr, Bin::Add, phi_acc, sum);
        let next_i = m.bin(b_hdr, Bin::Add, phi_i, c1);
        let more = m.cmp(b_hdr, pred::IULT, next_i, c8);
        m.terminate(b_hdr, Term::CondBr(more, b_hdr, b_exit));

        m.set_phi(phi_i, vec![(c0, b_pre), (next_i, b_hdr)]);
        m.set_phi(phi_acc, vec![(c0, b_pre), (next_acc, b_hdr)]);
        m.call(b_exit, f_store, vec![op_store, h_uav, c0, undef, next_acc, next_acc, next_acc, next_acc, mask15, c4]);
        m.terminate(b_exit, Term::Ret);

        // Full `ALL` pass pipeline (including `FIXED` / `hoist_host_tables`)
        // must respect `NonUniformResourceIndex` and `dx.op.discard` barriers.
        m.optimise(ALL);

        assert!(
            m.blocks[b_hdr].body.iter().any(|&id| matches!(
                m.insts[id as usize].op,
                Op::Call(cf, _) if m.funcs[cf as usize].name == "dx.op.createHandleFromHeap"
            )),
            "NonUniformResourceIndex createHandleFromHeap must stay inside loop header"
        );
        assert!(
            !m.blocks[b_pre].body.iter().any(|&id| matches!(
                m.insts[id as usize].op,
                Op::Call(cf, _) if m.funcs[cf as usize].name == "dx.op.createHandleFromHeap"
            )),
            "NonUniformResourceIndex createHandleFromHeap must NEVER hoist into preheader"
        );
        assert_eq!(
            m.blocks[b_pre]
                .body
                .iter()
                .filter(|&&id| matches!(
                    m.insts[id as usize].op,
                    Op::Call(cf, _) if m.funcs[cf as usize].name == "dx.op.rawBufferLoad.i32"
                ))
                .count(),
            1,
            "load after dx.op.discard must NOT hoist past discard into preheader"
        );
    }

    #[test]
    fn licm_hoists_nested_loops_and_unconditional_post_merge_only() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (c0, c1, c4, c8) = (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(8));

        let b_pre = k.b;
        let b_outer = k.m.new_block();
        let b_a = k.m.new_block();
        let b_b = k.m.new_block();
        let b_join = k.m.new_block();
        let b_inner = k.m.new_block();
        let b_exit = k.m.new_block();

        let base = k.m.call(b_pre, k.reads, vec![c0, c0]);
        k.m.terminate(b_pre, Term::Br(b_outer));

        let phi_o = k.m.phi(b_outer, i32t);
        let phi_acc = k.m.phi(b_outer, i32t);
        let c_diam = k.m.cmp(b_outer, pred::EQ, phi_o, c0);
        k.m.terminate(b_outer, Term::CondBr(c_diam, b_a, b_b));

        let cond_only = k.m.bin(b_a, Bin::Mul, base, c8);
        let a_val = k.m.bin(b_a, Bin::Add, cond_only, phi_o);
        k.m.terminate(b_a, Term::Br(b_join));

        let b_val = k.m.bin(b_b, Bin::Xor, phi_o, c1);
        k.m.terminate(b_b, Term::Br(b_join));

        let merged = k.m.phi(b_join, i32t);
        k.m.set_phi(merged, vec![(a_val, b_a), (b_val, b_b)]);
        let post_inv = k.m.bin(b_join, Bin::Add, base, c4);
        k.m.terminate(b_join, Term::Br(b_inner));

        let phi_i = k.m.phi(b_inner, i32t);
        let phi_in = k.m.phi(b_inner, i32t);
        let deep_inv = k.m.bin(b_inner, Bin::Mul, post_inv, c4);
        let step_sum = k.m.bin(b_inner, Bin::Add, phi_in, deep_inv);
        let step_sum = k.m.bin(b_inner, Bin::Add, step_sum, merged);
        let next_i = k.m.bin(b_inner, Bin::Add, phi_i, c1);
        let inner_more = k.m.cmp(b_inner, pred::IULT, next_i, c4);
        let b_outer_latch = k.m.new_block();
        k.m.terminate(b_inner, Term::CondBr(inner_more, b_inner, b_outer_latch));
        k.m.set_phi(phi_i, vec![(c0, b_join), (next_i, b_inner)]);
        k.m.set_phi(phi_in, vec![(phi_acc, b_join), (step_sum, b_inner)]);

        let next_o = k.m.bin(b_outer_latch, Bin::Add, phi_o, c1);
        let outer_more = k.m.cmp(b_outer_latch, pred::IULT, next_o, c4);
        k.m.terminate(b_outer_latch, Term::CondBr(outer_more, b_outer, b_exit));
        k.m.set_phi(phi_o, vec![(c0, b_pre), (next_o, b_outer_latch)]);
        k.m.set_phi(phi_acc, vec![(c0, b_pre), (step_sum, b_outer_latch)]);

        k.m.call(b_exit, k.writes, vec![step_sum, next_o]);
        k.m.terminate(b_exit, Term::Ret);

        k.m.optimise(ALL);

        let V::Inst(post_inv_id) = post_inv else { unreachable!() };
        let V::Inst(deep_inv_id) = deep_inv else { unreachable!() };
        let V::Inst(cond_only_id) = cond_only else { unreachable!() };
        assert!(
            k.m.blocks[b_pre].body.contains(&post_inv_id),
            "invariant op in unconditional post-merge block must hoist to outer preheader"
        );
        assert!(
            k.m.blocks[b_pre].body.contains(&deep_inv_id),
            "invariant op in nested inner loop header must hoist all the way to outer preheader"
        );
        assert!(
            k.m.blocks[b_a].body.contains(&cond_only_id),
            "op inside conditional diamond arm must remain in its conditional block"
        );
    }

    #[test]
    fn p6b_per_region_and_per_loop_fixed_and_vgpr_capped_licm() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        s.flags |= crate::emit::shader::flags::WAVE_OPS;
        let b0 = s.entry;
        let b_pre = s.m.new_block();
        let b_hdr = s.m.new_block();
        let b_after = s.m.new_block();
        let b_post = s.m.new_block();

        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(0);
        let h_t252 = s.root_srv_handle(SLOT_TABLES);
        let undef = s.m.undef(s.t.i32);
        let (c0, c1, c4, c8) = (s.m.i32(0), s.m.i32(1), s.m.i32(4), s.m.i32(8));
        let mask1 = s.m.i8(1);
        let mask15 = s.m.i8(15);

        // Pre-store region: two identical loads in b0 and b_pre (before any UAV write)
        // must CSE via per-region `FIXED` even though `b_after` writes a UAV later.
        let r_a = s.raw_buffer_load_i32(b0, h_srv, c0, 1, 4, true);
        let va = s.m.extract(b0, r_a, 0);
        let go = s.m.cmp(b0, pred::NE, va, c0);
        s.m.terminate(b0, Term::CondBr(go, b_pre, b_after));

        let r_b = s.raw_buffer_load_i32(b_pre, h_srv, c0, 1, 4, true);
        let vb = s.m.extract(b_pre, r_b, 0);
        s.m.terminate(b_pre, Term::Br(b_hdr));

        // Store-free loop in a UAV-writing shader: 5 distinct vec4 SRV loads (20 dwords > 16 cap)
        // plus 1 HostTable (t252) load. LICM must hoist at most 4 vec4 SRV loads (16 dwords)
        // + the uncapped HostTable load, keeping the 5th vec4 SRV load inside `b_hdr`.
        let phi_i = s.m.phi(b_hdr, s.t.i32);
        let phi_acc = s.m.phi(b_hdr, s.t.i32);
        let mut sum = phi_acc;
        for k in 0..5u32 {
            let off = s.m.i32(16 + k * 16);
            let lr = s.raw_buffer_load_i32(b_hdr, h_srv, off, 15, 4, true);
            for lane in 0..4u32 {
                let lx = s.m.extract(b_hdr, lr, lane);
                sum = s.m.bin(b_hdr, Bin::Add, sum, lx);
            }
        }
        let tbl_r = s.raw_buffer_load_i32(b_hdr, h_t252, c0, 1, 4, true);
        let tbl_v = s.m.extract(b_hdr, tbl_r, 0);
        sum = s.m.bin(b_hdr, Bin::Add, sum, tbl_v);
        let next_i = s.m.bin(b_hdr, Bin::Add, phi_i, c1);
        let more = s.m.cmp(b_hdr, pred::IULT, next_i, c8);
        s.m.terminate(b_hdr, Term::CondBr(more, b_hdr, b_after));
        s.m.set_phi(phi_i, vec![(c0, b_pre), (next_i, b_hdr)]);
        s.m.set_phi(phi_acc, vec![(vb, b_pre), (sum, b_hdr)]);

        let out_phi = s.m.phi(b_after, s.t.i32);
        s.m.set_phi(out_phi, vec![(va, b0), (sum, b_hdr)]);
        // UAV store in b_after: post-store block b_post MUST NOT reuse pre-store `r_a`!
        s.op(
            b_after,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, out_phi, out_phi, out_phi, out_phi, mask15, c4],
        );
        s.m.terminate(b_after, Term::Br(b_post));

        let r_post = s.raw_buffer_load_i32(b_post, h_srv, c0, 1, 4, true);
        let vp = s.m.extract(b_post, r_post, 0);
        s.op(
            b_post,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c4, undef, vp, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b_post, Term::Ret);

        s.m.optimise(ALL);

        let count_raw_loads = |m: &Module, blk: usize| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| {
                    matches!(
                        m.insts[id as usize].op,
                        Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"
                    )
                })
                .count()
        };
        assert_eq!(
            count_raw_loads(&s.m, b_hdr),
            1,
            "VGPR cap (16 dwords) must hoist 4 vec4 SRV loads + uncapped t252 and keep 5th vec4 in loop"
        );
        assert!(
            count_raw_loads(&s.m, b_pre) >= 4,
            "preheader must receive hoisted SRV + t252 loads (got {})",
            count_raw_loads(&s.m, b_pre)
        );
        // `b_after` and `b_post` may coalesce into `b_after`; check there is still a load after the first store.
        let post_store_loads = s.m.blocks[b_after]
            .body
            .iter()
            .chain(s.m.blocks[b_post].body.iter())
            .filter(|&&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Call(f, _) if s.m.funcs[f as usize].name == "dx.op.rawBufferLoad.i32"
                )
            })
            .count();
        assert_eq!(
            post_store_loads, 1,
            "post-store rawBufferLoad must NOT be CSE'd against pre-store load"
        );
        let mut dxil = s.finish();
        if let Ok(mut v) = crate::emit::validator::Validator::load(None) {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
    }

    #[test]
    fn p6b_fmad_fusion_int_fabs_peepholes_and_sink_pure_inputs() {
        let mut m = Module::default();
        let (void, i1t, i8t, i32t, f32t) =
            (m.void(), m.int(1), m.int(8), m.int(32), m.float());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let f_in_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_in_ty);
        let f_in = m.function("dx.op.loadInput.f32", f_in_ty, Some(Attr::ReadNone), false);
        let f_out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        m.ptr(f_out_ty);
        let f_out = m.function("dx.op.storeOutput.f32", f_out_ty, Some(Attr::NoUnwind), false);
        let f_u32_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_u32_ty);
        let f_u32 = m.function("dx.op.unary.i32", f_u32_ty, Some(Attr::ReadNone), false);
        let f_wrlf_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wrlf_ty);
        let f_wrlf = m.function("dx.op.waveReadLaneFirst.i32", f_wrlf_ty, Some(Attr::NoUnwind), false);
        let f_flat_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_flat_ty);
        let f_flat = m.function("dx.op.flattenedThreadIdInGroup.i32", f_flat_ty, Some(Attr::ReadNone), false);

        let b0 = m.new_block();
        let b_then = m.new_block();
        let b_join = m.new_block();

        let (c0, c1, c4, c6, c30, c63, c96, c118, c127, c128) = (
            m.i32(0), m.i32(1), m.i32(4), m.i32(6), m.i32(30), m.i32(63), m.i32(96), m.i32(118),
            m.i32(127), m.i32(128),
        );
        let (kabs, i8_0, i8_1, i8_2, undef) =
            (m.i32(0x7fff_ffff), m.i8(0), m.i8(1), m.i8(2), m.undef(i32t));
        let (f0_neg, f2) = (m.f32(0x8000_0000), m.f32(2.0f32.to_bits()));

        // Entry `loadInput.f32` used ONLY in `b_then` must sink from `b0` into `b_then`.
        let in0 = m.call(b0, f_in, vec![c4, c0, c0, i8_0, undef]);
        let in1 = m.call(b0, f_in, vec![c4, c0, c0, i8_1, undef]);
        let in2 = m.call(b0, f_in, vec![c4, c0, c0, i8_2, undef]);
        let flat = m.call(b0, f_flat, vec![c96]);
        // `((flat >> 6) << 6) + (flat & 63)` -> `flat`.
        let hi_shr = m.bin(b0, Bin::LShr, flat, c6);
        let hi = m.bin(b0, Bin::Shl, hi_shr, c6);
        let lo = m.bin(b0, Bin::And, flat, c63);
        let recon = m.bin(b0, Bin::Add, hi, lo);
        // `Bfrev(30, 1)` -> `0x8000_0000`, `waveReadLaneFirst(const)` -> const,
        // `128 < ((recon & 127) + 1)` -> `false`.
        let rev1 = m.call(b0, f_u32, vec![c30, c1]);
        let wf_k = m.call(b0, f_wrlf, vec![c118, rev1]);
        let recon_m = m.bin(b0, Bin::And, recon, c127);
        let bound_v = m.bin(b0, Bin::Add, recon_m, c1);
        let always_false = m.cmp(b0, pred::IULT, c128, bound_v);
        let cond = m.cmp(b0, pred::NE, recon, c0);
        let cond = m.bin(b0, Bin::Or, cond, always_false);
        m.terminate(b0, Term::CondBr(cond, b_then, b_join));

        // Inside `b_then`: `int_fabs`, `double_fneg`, separate `fmul + fadd` & `fmul - fsub`
        // (must NOT be auto-contracted to `FMad`), `wf_k` const-folded.
        let bits = m.cast(b_then, Cast::Bitcast, in2, i32t);
        let masked = m.bin(b_then, Bin::And, bits, kabs);
        let abs_f = m.cast(b_then, Cast::Bitcast, masked, f32t);
        let neg1 = m.bin(b_then, Bin::Sub, f0_neg, in0);
        let neg2 = m.bin(b_then, Bin::Sub, f0_neg, neg1);
        let prod = m.bin(b_then, Bin::Mul, neg2, abs_f);
        let sum = m.bin(b_then, Bin::Add, prod, f2);
        let prod2 = m.bin(b_then, Bin::Mul, in0, in2);
        let diff = m.bin(b_then, Bin::Sub, sum, prod2);
        let wf_f = m.cast(b_then, Cast::UiToFp, wf_k, f32t);
        let res = m.bin(b_then, Bin::Add, diff, wf_f);
        let op5 = m.i32(5);
        m.call(b_then, f_out, vec![op5, c0, c0, i8_0, res]);
        m.terminate(b_then, Term::Br(b_join));

        m.call(b_join, f_out, vec![op5, c0, c0, i8_1, in1]);
        m.terminate(b_join, Term::Ret);
        let _ = i1t;

        m.optimise(ALL);
        m.write();

        // 1. `in0` and `in2` must have sunk out of `b0` into `b_then` (no quad ops present).
        let b0_loads = m.blocks[b0]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    m.insts[id as usize].op,
                    Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.loadInput.f32"
                )
            })
            .count();
        assert_eq!(b0_loads, 0, "all entry loadInput.f32 must sink out of b0 to b_then / b_join");

        // 2. `int_fabs` -> `dx.op.unary.f32(6)`, while separate `fmul+fadd` / `fmul-fsub` stay unfused!
        let has_fabs = m.blocks[b_then].body.iter().any(|&id| {
            matches!(
                &m.insts[id as usize].op,
                Op::Call(f, args)
                    if m.funcs[*f as usize].name == "dx.op.unary.f32"
                        && m.int_k(args[0]) == Some((32, 6))
            )
        });
        let has_fmad = m.blocks[b_then].body.iter().any(|&id| {
            matches!(
                &m.insts[id as usize].op,
                Op::Call(f, args)
                    if m.funcs[*f as usize].name == "dx.op.tertiary.f32"
                        && m.int_k(args[0]) == Some((32, 46))
            )
        });
        assert!(has_fabs, "bitcast(and(bitcast(f), 0x7fffffff)) must rewrite to FAbs(6)");
        assert!(!has_fmad, "automatic FMad contraction must NOT rewrite separate fmul+fadd/fsub");

        // 3. `Bfrev(30, 1)` and `waveReadLaneFirst(const)` must both vanish completely.
        let any_wrlf_or_bfrev = m.blocks.iter().flat_map(|b| &b.body).any(|&id| {
            matches!(
                &m.insts[id as usize].op,
                Op::Call(f, _)
                    if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32"
                        || m.funcs[*f as usize].name == "dx.op.unary.i32"
            )
        });
        assert!(!any_wrlf_or_bfrev, "Bfrev(const) and waveReadLaneFirst(const) must fold away");
    }

    #[test]
    fn p6b_merge_same_cond_diamonds_uniform_wrlf_and_base_umin_hoist() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        s.flags |= crate::emit::shader::flags::WAVE_OPS;
        let b0 = s.entry;
        let t1 = s.m.new_block();
        let j1 = s.m.new_block();
        let t2 = s.m.new_block();
        let j2 = s.m.new_block();

        let h_cbv = s.user_data_handle();
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let (c0, c4, c8, c12, c16) =
            (s.m.i32(0), s.m.i32(4), s.m.i32(8), s.m.i32(12), s.m.i32(16));
        let mask1 = s.m.i8(1);
        let i32t = s.t.i32;

        // Uniform CBV load -> `waveReadLaneFirst` must be eliminated;
        // per-lane `flattenedThreadIdInGroup` -> `waveReadLaneFirst` must stay!
        let cbuf_ret = s.m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let cb = s.op(b0, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ret, 59, &[h_cbv, c0]);
        let cb0 = s.m.extract(b0, cb, 0);
        let unif_wrlf = s.op(b0, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[cb0]);
        let flat = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let lane_wrlf = s.op(b0, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);

        // 4 sibling loads at 16B-aligned `base + 0/4/8/12`, each with `UMin(off, 0x7fff_ffc0)`:
        // `hoist_base_chain_umin` hoists to 1 `UMin(base, CAP)` + `add(delta)`, unlocking
        // `coalesce_raw_loads` -> 1 `rawBufferLoad.i32(mask=15, align=16)`!
        let base = s.m.bin(b0, Bin::Shl, unif_wrlf, c4);
        let mut vals = Vec::new();
        for d in [c0, c4, c8, c12] {
            let off = s.m.bin(b0, Bin::Add, base, d);
            let lr = s.raw_buffer_load_i32(b0, h_srv, off, 1, 4, false);
            vals.push(s.m.extract(b0, lr, 0));
        }

        // Two adjacent `if (flat < cb0)` diamonds with a pure op between them -> must merge into 1!
        let cond = s.m.cmp(b0, pred::IULT, flat, cb0);
        s.m.terminate(b0, Term::CondBr(cond, t1, j1));

        s.op(
            t1,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, vals[0], undef, undef, undef, mask1, c4],
        );
        s.m.terminate(t1, Term::Br(j1));

        let sum12 = s.m.bin(j1, Bin::Add, vals[1], vals[2]);
        let sum123 = s.m.bin(j1, Bin::Add, sum12, vals[3]);
        s.m.terminate(j1, Term::CondBr(cond, t2, j2));

        let out2 = s.m.bin(t2, Bin::Add, sum123, lane_wrlf);
        s.op(
            t2,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c16, undef, out2, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(t2, Term::Br(j2));
        s.m.terminate(j2, Term::Ret);

        s.m.optimise(ALL);

        // 1. Only 1 `waveReadLaneFirst` (the per-lane `flat` one) survives.
        let wrlf_cnt = s
            .m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Call(f, _) if s.m.funcs[f as usize].name == "dx.op.waveReadLaneFirst.i32"
                )
            })
            .count();
        assert_eq!(wrlf_cnt, 1, "uniform waveReadLaneFirst must vanish while per-lane one stays");

        // 2. Adjacent diamonds merged: only 1 `CondBr` remains across the whole module.
        let cond_brs = s
            .m
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Some(Term::CondBr(..))))
            .count();
        assert_eq!(cond_brs, 1, "two adjacent same-cond diamonds must merge into 1 CondBr");

        // 3. 4 clamped 16B-aligned sibling loads hoisted UMin & coalesced to 1 `mask=15, align=16` load!
        let loads: Vec<(u8, u32)> = s
            .m
            .blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((
                        s.m.int_k(args[4]).unwrap().1 as u8,
                        s.m.int_k(args[5]).unwrap().1 as u32,
                    ))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            loads,
            vec![(15, 16)],
            "4 sibling clamped 16B-aligned loads must hoist UMin and coalesce into 1 mask=15 align=16 load"
        );

        let mut dxil = s.finish();
        if let Ok(mut v) = crate::emit::validator::Validator::load(None) {
            v.validate(&mut dxil).expect("DXIL validation failed");
        }
    }

    #[test]
    fn canonical_facts_propagate_flipped_comparisons() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
        } = diamond();
        // Entry branches on `x <u y`.
        // In `then`: `y >u x` is true, `y <=u x` is false.
        let flipped_true = m.cmp(then, pred::IUGT, y, x);
        let flipped_false = m.cmp(then, pred::IULE, y, x);
        let s1 = m.select(then, flipped_true, x, y);
        let s2 = m.select(then, flipped_false, x, y);
        m.call(then, writes, vec![s1, s2]);
        // In `other`: `y <=u x` is true, `y >u x` is false.
        let o1 = m.cmp(other, pred::IULE, y, x);
        let o2 = m.cmp(other, pred::IUGT, y, x);
        let s3 = m.select(other, o1, x, y);
        let s4 = m.select(other, o2, x, y);
        m.call(other, writes, vec![s3, s4]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[x, y]]);
        m.write();
    }

    #[test]
    fn canonical_reuse_dedups_flipped_int_and_float_compares() {
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        let ci1 = m.cmp(b, pred::IULT, x, y);
        let ci2 = m.cmp(b, pred::IUGT, y, x);
        let eq1 = m.cmp(b, pred::EQ, x, y);
        let eq2 = m.cmp(b, pred::EQ, y, x);
        let cf1 = m.cmp(b, pred::OLT, fx, fy);
        let cf2 = m.cmp(b, pred::OGT, fy, fx);
        let uf1 = m.cmp(b, pred::ULT, fx, fy);
        let uf2 = m.cmp(b, pred::UGT, fy, fx);

        let s_int = m.select(b, ci2, x, y);
        let s_eq = m.select(b, eq2, x, y);
        let s_ord = m.select(b, cf2, x, y);
        let s_unord = m.select(b, uf2, x, y);
        m.call(b, writes, vec![s_int, s_eq]);
        m.call(b, writes, vec![s_ord, s_unord]);
        m.terminate(b, Term::Ret);

        m.optimise(REUSE | DEAD);
        let body = &m.blocks[b].body;
        assert_eq!(body.iter().filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..))).count(), 4);
        let cmp_conds: Vec<V> = body
            .iter()
            .filter_map(|&id| match m.insts[id as usize].op {
                Op::Select(c, _, _) => Some(c),
                _ => None,
            })
            .collect();
        assert_eq!(cmp_conds, vec![ci1, eq1, cf1, uf1]);
        m.write();
    }

    fn eval_float_cmp(p: u8, x_bits: u32, y_bits: u32) -> bool {
        let a = f32::from_bits(x_bits);
        let b = f32::from_bits(y_bits);
        if a.is_nan() || b.is_nan() {
            (p & 8) != 0
        } else {
            (p & 1 != 0 && a == b) || (p & 2 != 0 && a > b) || (p & 4 != 0 && a < b)
        }
    }

    fn eval_int_cmp(p: u8, x: u32, y: u32) -> bool {
        match p {
            pred::EQ => x == y,
            pred::NE => x != y,
            pred::IUGT => x > y,
            pred::IUGE => x >= y,
            pred::IULT => x < y,
            pred::IULE => x <= y,
            pred::SGT => (x as i32) > (y as i32),
            pred::SGE => (x as i32) >= (y as i32),
            pred::SLT => (x as i32) < (y as i32),
            pred::SLE => (x as i32) <= (y as i32),
            _ => panic!("unexpected integer predicate {p}"),
        }
    }

    #[test]
    fn sink_pure_inputs_respects_quad_ops_block0_discard_unreachable_phi_and_diamonds() {
        // 1. Shader with quad-sensitive ops (`sample.f32`, `DerivCoarseX(83)`, `quadOp.i32`)
        //    must NEVER sink `loadInput` out of block 0 or past a block-0 `discard`, and must
        //    ignore unreachable PHI predecessors cleanly.
        for kind in ["sample", "deriv", "quad_op"] {
            let mut m = Module::default();
            let (void, i1t, i8t, i32t, f32t) =
                (m.void(), m.int(1), m.int(8), m.int(32), m.float());
            let main_ty = m.func_ty(void, vec![]);
            m.ptr(main_ty);
            m.function("main", main_ty, None, true);

            let f_in_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
            m.ptr(f_in_ty);
            let f_in = m.function("dx.op.loadInput.f32", f_in_ty, Some(Attr::ReadNone), false);
            let f_out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
            m.ptr(f_out_ty);
            let f_out = m.function("dx.op.storeOutput.f32", f_out_ty, Some(Attr::NoUnwind), false);
            let f_disc_ty = m.func_ty(void, vec![i32t, i1t]);
            m.ptr(f_disc_ty);
            let f_disc = m.function("dx.op.discard", f_disc_ty, Some(Attr::NoUnwind), false);
            let f_u_ty = m.func_ty(f32t, vec![i32t, f32t]);
            m.ptr(f_u_ty);
            let f_u = m.function("dx.op.unary.f32", f_u_ty, Some(Attr::ReadNone), false);
            let f_q_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(f_q_ty);
            let f_q = m.function("dx.op.quadOp.i32", f_q_ty, Some(Attr::NoUnwind), false);
            let res_f32 = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
            let f_samp_ty = m.func_ty(res_f32, vec![i32t, f32t]);
            m.ptr(f_samp_ty);
            let f_samp = m.function("dx.op.sample.f32", f_samp_ty, Some(Attr::ReadOnly), false);

            let b0 = m.new_block();
            let b_then = m.new_block();
            let b_join = m.new_block();
            let b_dead = m.new_block();

            let (c0, c1, c4, op5, op60, op82, op83, op123) = (
                m.i32(0), m.i32(1), m.i32(4), m.i32(5), m.i32(60), m.i32(82), m.i32(83), m.i32(123),
            );
            let (i8_0, i8_1, undef) = (m.i8(0), m.i8(1), m.undef(i32t));
            let f0 = m.f32(0.0f32.to_bits());
            let f1 = m.f32(1.0f32.to_bits());

            let in0 = m.call(b0, f_in, vec![c4, c0, c0, i8_0, undef]);
            let in_cond = m.call(b0, f_in, vec![c4, c0, c0, i8_1, undef]);
            // Unrelated ALU before `discard` so `sink_pure_inputs` would try to sink `in0` past `discard`.
            let disc_cond = m.cmp(b0, pred::OLT, in_cond, f0);
            let _disc = m.call(b0, f_disc, vec![op82, disc_cond]);
            let br_cond = m.cmp(b0, pred::OGT, in_cond, f1);
            m.terminate(b0, Term::CondBr(br_cond, b_then, b_join));

            let qval = match kind {
                "sample" => {
                    let s = m.call(b_then, f_samp, vec![op60, in0]);
                    m.extract(b_then, s, 0)
                }
                "deriv" => m.call(b_then, f_u, vec![op83, in0]),
                _ => {
                    let bits = m.cast(b_then, Cast::Bitcast, in0, i32t);
                    let q = m.call(b_then, f_q, vec![op123, bits, c1]);
                    m.cast(b_then, Cast::Bitcast, q, f32t)
                }
            };
            m.call(b_then, f_out, vec![op5, c0, c0, i8_0, qval]);
            m.terminate(b_then, Term::Br(b_join));

            // Unreachable predecessor feeding a PHI referencing `in0` must NOT corrupt `lca`.
            m.terminate(b_dead, Term::Ret);
            let phi = m.phi(b_join, f32t);
            m.set_phi(phi, vec![(f0, b0), (qval, b_then), (in0, b_dead)]);
            m.call(b_join, f_out, vec![op5, c0, c0, i8_1, phi]);
            m.terminate(b_join, Term::Ret);

            m.sink_pure_inputs();

            let disc_pos = m.blocks[b0]
                .body
                .iter()
                .position(|&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.discard"))
                .expect("discard in b0");
            let load_positions: Vec<usize> = m.blocks[b0]
                .body
                .iter()
                .enumerate()
                .filter_map(|(pos, &id)| {
                    matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.loadInput.f32")
                        .then_some(pos)
                })
                .collect();
            assert_eq!(
                load_positions.len(),
                2,
                "{kind}: both loadInput.f32 must remain in block 0 (never sunk into b_then)"
            );
            assert!(
                load_positions.iter().all(|&p| p < disc_pos),
                "{kind}: loadInput.f32 must NEVER sink past block-0 discard (loads={load_positions:?}, disc={disc_pos})"
            );
        }

        // 2. `merge_same_cond_diamonds` must keep `loadInput.*` in unconditional `h1` (for_h1),
        //    NEVER sinking it into `t1` (`for_t2` inside the divergent `if (c1)` branch).
        let mut m = Module::default();
        let (void, i8t, i32t, f32t) = (m.void(), m.int(8), m.int(32), m.float());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_in_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_in_ty);
        let f_in = m.function("dx.op.loadInput.f32", f_in_ty, Some(Attr::ReadNone), false);
        let f_out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        m.ptr(f_out_ty);
        let f_out = m.function("dx.op.storeOutput.f32", f_out_ty, Some(Attr::NoUnwind), false);

        let h1 = m.new_block();
        let t1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let j2 = m.new_block();
        let (c0, c4, op5, i8_0, i8_1, undef) =
            (m.i32(0), m.i32(4), m.i32(5), m.i8(0), m.i8(1), m.undef(i32t));
        let f0 = m.f32(0.0f32.to_bits());
        let a = m.call(h1, f_in, vec![c4, c0, c0, i8_0, undef]);
        let cond = m.cmp(h1, pred::OGT, a, f0);
        m.terminate(h1, Term::CondBr(cond, t1, j1));
        m.call(t1, f_out, vec![op5, c0, c0, i8_0, a]);
        m.terminate(t1, Term::Br(j1));
        // `b` is a `loadInput.f32` in `j1` used ONLY inside `t2`: diamond merge must hoist it
        // to unconditional `h1`, NEVER sink it into divergent `t1`!
        let b_in = m.call(j1, f_in, vec![c4, c0, c0, i8_1, undef]);
        m.terminate(j1, Term::CondBr(cond, t2, j2));
        m.call(t2, f_out, vec![op5, c0, c0, i8_1, b_in]);
        m.terminate(t2, Term::Br(j2));
        m.terminate(j2, Term::Ret);

        let effects = m.effects();
        assert!(m.merge_same_cond_diamonds(&effects));
        let t1_loads = m.blocks[t1]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.loadInput.f32"))
            .count();
        let h1_loads = m.blocks[h1]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Call(f, _) if m.funcs[f as usize].name == "dx.op.loadInput.f32"))
            .count();
        assert_eq!(t1_loads, 0, "merge_same_cond_diamonds must NOT sink loadInput into divergent t1");
        assert_eq!(h1_loads, 2, "merge_same_cond_diamonds must keep j1 loadInput in unconditional h1");
    }

    #[test]
    fn coalesce_raw_loads_multi_flush_one_block_preserves_ssa_and_store_order() {
        // ONE basic block with:
        //  - RawSrv group 1 (out-of-order: off+4 then off+0 with pure ALU offset) BEFORE a store
        //  - `rawBufferStore` (`Effect::Writes`, flushes RawSrv segment 1!)
        //  - RawSrv group 2 (out-of-order: off+4 then off+0 with pure ALU offset) AFTER the store
        //  - HostTable (`t252`) group spanning the block and sharing an offset ALU op!
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        let b = s.entry;

        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(0);
        let h_tbl = s.root_srv_handle(crate::emit::shader::SLOT_TABLES);
        let undef = s.m.undef(s.t.i32);
        let (c0, c4, c8, c16, c32, c36) = (
            s.m.i32(0), s.m.i32(4), s.m.i32(8), s.m.i32(16), s.m.i32(32), s.m.i32(36),
        );
        let mask1 = s.m.i8(1);
        let flat = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let base = s.m.bin(b, Bin::Shl, flat, c4);

        // HostTable load #1 (high offset) before store.
        let h_hi_off = s.m.bin(b, Bin::Add, base, c36);
        let h_hi = s.raw_buffer_load_i32(b, h_tbl, h_hi_off, 1, 4, true);
        let hv_hi = s.m.extract(b, h_hi, 0);

        // RawSrv group 1 (BEFORE store): off+4 then off+0 (needs OOO move of `r1_lo` + `r1_lo_off`).
        let r1_hi_off = s.m.bin(b, Bin::Add, base, c4);
        let r1_hi = s.raw_buffer_load_i32(b, h_srv, r1_hi_off, 1, 4, true);
        let rv1_hi = s.m.extract(b, r1_hi, 0);
        let r1_lo_off = s.m.bin(b, Bin::Add, base, c0);
        let r1_lo = s.raw_buffer_load_i32(b, h_srv, r1_lo_off, 1, 4, true);
        let rv1_lo = s.m.extract(b, r1_lo, 0);
        let sum1 = s.m.bin(b, Bin::Add, rv1_hi, rv1_lo);

        // Effect::Writes barrier separating RawSrv group 1 and group 2.
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, sum1, undef, undef, undef, mask1, c4],
        );

        // RawSrv group 2 (AFTER store): off+20 then off+16 using shared pure ALU op `shared_off`!
        let r2_hi_off = s.m.bin(b, Bin::Add, base, c36);
        let r2_hi = s.raw_buffer_load_i32(b, h_srv, r2_hi_off, 1, 4, true);
        let rv2_hi = s.m.extract(b, r2_hi, 0);
        let shared_off = s.m.bin(b, Bin::Add, base, c32);
        let r2_lo = s.raw_buffer_load_i32(b, h_srv, shared_off, 1, 4, true);
        let rv2_lo = s.m.extract(b, r2_lo, 0);

        // HostTable load #2 (low offset) sharing `shared_off`!
        let h_lo = s.raw_buffer_load_i32(b, h_tbl, shared_off, 1, 4, true);
        let hv_lo = s.m.extract(b, h_lo, 0);

        let total = s.m.bin(b, Bin::Add, rv2_hi, rv2_lo);
        let total = s.m.bin(b, Bin::Add, total, hv_hi);
        let total = s.m.bin(b, Bin::Add, total, hv_lo);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c8, undef, total, undef, undef, undef, mask1, c4],
        );
        let _ = c16;
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);

        // 1. Zero duplicate instruction IDs and strict SSA dominance order within block `b`!
        let mut defined: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut store_positions = Vec::new();
        let mut raw_srv_positions = Vec::new();
        for (pos, &id) in s.m.blocks[b].body.iter().enumerate() {
            for_each_operand(&s.m.insts[id as usize].op, |v| {
                if let V::Inst(src) = v {
                    assert!(
                        defined.contains(&src),
                        "SSA violation in block {b}: inst {id} at pos {pos} uses undefined/later inst {src}"
                    );
                }
            });
            assert!(defined.insert(id), "duplicate inst id {id} in block {b}");
            if let Op::Call(f, args) = &s.m.insts[id as usize].op {
                let name = s.m.funcs[*f as usize].name.as_str();
                if name == "dx.op.rawBufferStore.i32" {
                    store_positions.push(pos);
                } else if name == "dx.op.rawBufferLoad.i32" && args[1] == h_srv {
                    raw_srv_positions.push(pos);
                }
            }
        }
        assert_eq!(store_positions.len(), 2, "both rawBufferStores must survive");
        assert_eq!(
            raw_srv_positions.len(),
            2,
            "two RawSrv groups (before & after store) must each coalesce to 1 load: {raw_srv_positions:?}"
        );
        assert!(
            raw_srv_positions[0] < store_positions[0] && raw_srv_positions[1] > store_positions[0],
            "RawSrv loads must NEVER move across rawBufferStore (loads={raw_srv_positions:?}, stores={store_positions:?})"
        );
        let mut dxil = s.finish();
        if let Ok(mut v) = crate::emit::validator::Validator::load(None) {
            v.validate(&mut dxil).expect("multi-flush coalesced DXIL validation failed");
        }
    }

    #[test]
    fn canonical_cmp_preserves_semantics_exhaustively() {
        let float_vals: [u32; 10] = [
            0x7fc0_0001, // +qNaN
            0xffc0_0001, // -qNaN
            0xff80_0000, // -inf
            (-1.0f32).to_bits(),
            0x8000_0000, // -0.0
            0x0000_0000, // +0.0
            0x8000_0001, // -denorm
            0x0000_0001, // +denorm
            1.0f32.to_bits(),
            0x7f80_0000, // +inf
        ];
        for p in 1..=14u8 {
            for (vx, vy) in [(V::Inst(0), V::Inst(1)), (V::Inst(1), V::Inst(0))] {
                let (cp, cx, cy) = canonical_cmp(p, vx, vy);
                let (cp2, cx2, cy2) = canonical_cmp(cp, cx, cy);
                assert_eq!((cp, cx, cy), (cp2, cx2, cy2), "idempotence failed for fcmp {p}");
                for &x in &float_vals {
                    for &y in &float_vals {
                        let (rx, ry) = if vx == V::Inst(0) { (x, y) } else { (y, x) };
                        let (cx_bits, cy_bits) = if cx == vx { (rx, ry) } else { (ry, rx) };
                        assert_eq!(
                            eval_float_cmp(p, rx, ry),
                            eval_float_cmp(cp, cx_bits, cy_bits),
                            "fcmp {p} -> {cp} mismatch on ({x:#x}, {y:#x})"
                        );
                    }
                }
            }
        }
        let int_vals: [u32; 5] = [0, 1, i32::MAX as u32, i32::MIN as u32, u32::MAX];
        for p in pred::EQ..=pred::SLE {
            for (vx, vy) in [(V::Inst(0), V::Inst(1)), (V::Inst(1), V::Inst(0))] {
                let (cp, cx, cy) = canonical_cmp(p, vx, vy);
                let (cp2, cx2, cy2) = canonical_cmp(cp, cx, cy);
                assert_eq!((cp, cx, cy), (cp2, cx2, cy2), "idempotence failed for icmp {p}");
                for &x in &int_vals {
                    for &y in &int_vals {
                        let (rx, ry) = if vx == V::Inst(0) { (x, y) } else { (y, x) };
                        let (cx_bits, cy_bits) = if cx == vx { (rx, ry) } else { (ry, rx) };
                        assert_eq!(
                            eval_int_cmp(p, rx, ry),
                            eval_int_cmp(cp, cx_bits, cy_bits),
                            "icmp {p} -> {cp} mismatch on ({x:#x}, {y:#x})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn opposite_is_exact_negation() {
        let float_vals: [u32; 8] = [
            0x7fc0_0001,
            0xffc0_0000,
            0xff80_0000,
            0x8000_0000,
            0x0000_0000,
            0x8000_0001,
            1.0f32.to_bits(),
            0x7f80_0000,
        ];
        for p in 1..=14u8 {
            let opp = opposite(p);
            for &x in &float_vals {
                for &y in &float_vals {
                    assert_eq!(
                        eval_float_cmp(opp, x, y),
                        !eval_float_cmp(p, x, y),
                        "opposite({p})={opp} failed on ({x:#x}, {y:#x})"
                    );
                }
            }
        }
        let int_vals: [u32; 5] = [0, 1, i32::MAX as u32, i32::MIN as u32, u32::MAX];
        for p in pred::EQ..=pred::SLE {
            let opp = opposite(p);
            for &x in &int_vals {
                for &y in &int_vals {
                    assert_eq!(
                        eval_int_cmp(opp, x, y),
                        !eval_int_cmp(p, x, y),
                        "opposite({p})={opp} failed on ({x:#x}, {y:#x})"
                    );
                }
            }
        }
    }

    #[test]
    fn simplify_legacy_mul_keeps_guard_for_f16_rounding_and_lane_shuffles() {
        let mut m = Module::default();
        let (void, i8t, i32t, f32t, f16t) =
            (m.void(), m.int(8), m.int(32), m.float(), m.half());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let f_in_ty = m.func_ty(f32t, vec![i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_in_ty);
        let f_in = m.function("dx.op.loadInput.f32", f_in_ty, Some(Attr::ReadNone), false);
        let f_out_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t]);
        m.ptr(f_out_ty);
        let f_out = m.function("dx.op.storeOutput.f32", f_out_ty, Some(Attr::NoUnwind), false);
        let f_u_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(f_u_ty);
        let f_u = m.function("dx.op.unary.f32", f_u_ty, Some(Attr::ReadNone), false);
        let f_f32_to_f16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        m.ptr(f_f32_to_f16_ty);
        let f_to16 = m.function("dx.op.legacyF32ToF16", f_f32_to_f16_ty, Some(Attr::ReadNone), false);
        let f_f16_to_f32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(f_f16_to_f32_ty);
        let f_from16 = m.function("dx.op.legacyF16ToF32", f_f16_to_f32_ty, Some(Attr::ReadNone), false);
        let f_wla_ty = m.func_ty(f32t, vec![i32t, f32t, i32t]);
        m.ptr(f_wla_ty);
        let f_wla = m.function("dx.op.waveReadLaneAt.f32", f_wla_ty, Some(Attr::NoUnwind), false);
        let f_qop = m.function("dx.op.quadOp.f32", f_wla_ty, Some(Attr::NoUnwind), false);

        let b = m.new_block();
        let (c0, c1, c4, op5, op7, op117, op123, op130, op131) = (
            m.i32(0), m.i32(1), m.i32(4), m.i32(5), m.i32(7), m.i32(117), m.i32(123), m.i32(130), m.i32(131),
        );
        let (i8_0, i8_1, i8_2, i8_3, undef) = (m.i8(0), m.i8(1), m.i8(2), m.i8(3), m.undef(i32t));
        let f0 = m.f32(0.0f32.to_bits());
        let f1 = m.f32(1.0f32.to_bits());
        let f09999 = m.f32(0.9999f32.to_bits());

        let x = m.call(b, f_in, vec![c4, c0, c0, i8_0, undef]);
        let y = m.call(b, f_in, vec![c4, c0, c0, i8_1, undef]);
        let sat = m.call(b, f_u, vec![op7, x]);
        let scaled = m.bin(b, Bin::Mul, sat, f09999);

        let emit_lm = |m: &mut Module, a: V, bb: V| -> V {
            let prod = m.bin(b, Bin::Mul, a, bb);
            let za = m.cmp(b, pred::OEQ, a, f0);
            let zb = m.cmp(b, pred::OEQ, bb, f0);
            let any_z = m.bin(b, Bin::Or, za, zb);
            m.select(b, any_z, f0, prod)
        };

        // 1. Astra counterexample via `Cast::FpTrunc -> Cast::FpExt`:
        //    `half(saturate(x) * 0.9999)` rounds UP to `1.0`, so `1.0 / (1.0 - h)` can be `+Inf`!
        let h_trunc = m.cast(b, Cast::FpTrunc, scaled, f16t);
        let h_ext = m.cast(b, Cast::FpExt, h_trunc, f32t);
        let denom1 = m.bin(b, Bin::Sub, f1, h_ext);
        let inv1 = m.bin(b, Bin::SDiv, f1, denom1);
        let lm1 = emit_lm(&mut m, inv1, y);

        // 2. Same counterexample via `legacyF32ToF16 -> legacyF16ToF32`:
        let h_leg = m.call(b, f_to16, vec![op130, scaled]);
        let h_leg_f = m.call(b, f_from16, vec![op131, h_leg]);
        let denom2 = m.bin(b, Bin::Sub, f1, h_leg_f);
        let inv2 = m.bin(b, Bin::SDiv, f1, denom2);
        let lm2 = emit_lm(&mut m, inv2, y);

        // 3. `waveReadLaneAt` and `quadOp` can read inactive lanes (undefined/NaN/Inf),
        //    so `legacy_mul(shuf, sat)` must NOT drop the partner guard!
        let wla = m.call(b, f_wla, vec![op117, sat, c1]);
        let qop = m.call(b, f_qop, vec![op123, sat, c1]);
        let lm3 = emit_lm(&mut m, wla, sat);
        let lm4 = emit_lm(&mut m, qop, sat);

        m.call(b, f_out, vec![op5, c0, c0, i8_0, lm1]);
        m.call(b, f_out, vec![op5, c0, c0, i8_1, lm2]);
        m.call(b, f_out, vec![op5, c0, c0, i8_2, lm3]);
        m.call(b, f_out, vec![op5, c0, c0, i8_3, lm4]);
        m.terminate(b, Term::Ret);

        let mut vis = Vec::new();
        assert_eq!(m.max_abs_f32(h_ext, 8, &mut vis), Some(1.0));
        vis.clear();
        assert_eq!(m.min_val_f32(denom1, 8, &mut vis), Some(0.0));
        vis.clear();
        assert_eq!(m.max_abs_f32(inv1, 8, &mut vis), None);
        vis.clear();
        assert_eq!(m.max_abs_f32(inv2, 8, &mut vis), None);
        vis.clear();
        assert_eq!(m.max_abs_f32(wla, 8, &mut vis), None);
        vis.clear();
        assert_eq!(m.max_abs_f32(qop, 8, &mut vis), None);

        m.simplify_legacy_mul();
        // All 4 `legacy_mul` selects must survive (NONE proven finite*finite!).
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 4,
            "f16 outward-rounded 1/(1-h) and inactive-lane shuffles must keep legacy_mul guards"
        );
    }

    #[test]
    fn raw_access_align_caps_by_mask_width() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let (c0, c4, c16, c32, c48, c64, c68, c72) = (
            s.m.i32(0), s.m.i32(4), s.m.i32(16), s.m.i32(32), s.m.i32(48),
            s.m.i32(64), s.m.i32(68), s.m.i32(72),
        );
        // 16B-aligned loads with mask=1, 3, 7, 15 + 3 scalar loads that coalesce to mask=7.
        let l1 = s.raw_buffer_load_i32(b, h_srv, c0, 1, 4, true);
        let l3 = s.raw_buffer_load_i32(b, h_srv, c16, 3, 4, true);
        let l7 = s.raw_buffer_load_i32(b, h_srv, c32, 7, 4, true);
        let l15 = s.raw_buffer_load_i32(b, h_srv, c48, 15, 4, true);
        let c3_0 = s.raw_buffer_load_i32(b, h_srv, c64, 1, 4, true);
        let c3_1 = s.raw_buffer_load_i32(b, h_srv, c68, 1, 4, true);
        let c3_2 = s.raw_buffer_load_i32(b, h_srv, c72, 1, 4, true);
        let mut acc = s.m.extract(b, l1, 0);
        for (r, lanes) in [(l3, 2u32), (l7, 3), (l15, 4)] {
            for lane in 0..lanes {
                let v = s.m.extract(b, r, lane);
                acc = s.m.bin(b, Bin::Add, acc, v);
            }
        }
        for r in [c3_0, c3_1, c3_2] {
            let v = s.m.extract(b, r, 0);
            acc = s.m.bin(b, Bin::Add, acc, v);
        }
        let mask1 = s.m.i8(1);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, acc, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let loads: Vec<(u32, u8, u32)> = s.m.blocks[b]
            .body
            .iter()
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                    Some((
                        s.m.int_k(args[2]).unwrap().1 as u32,
                        s.m.int_k(args[4]).unwrap().1 as u8,
                        s.m.int_k(args[5]).unwrap().1 as u32,
                    ))
                }
                _ => None,
            })
            .collect();
        assert!(loads.contains(&(0, 1, 4)), "mask=1 must cap align to 4: {loads:?}");
        assert!(loads.contains(&(16, 3, 8)), "mask=3 must cap align to 8: {loads:?}");
        assert!(loads.contains(&(32, 7, 4)), "mask=7 must cap align to 4: {loads:?}");
        assert!(loads.contains(&(48, 15, 16)), "mask=15 at 16B offset upgrades to align=16: {loads:?}");
        assert!(loads.contains(&(64, 7, 4)), "coalesced 3-dword mask=7 must cap align to 4: {loads:?}");
        assert_eq!(Module::raw_access_align(1, 16), 4);
        assert_eq!(Module::raw_access_align(3, 16), 8);
        assert_eq!(Module::raw_access_align(3, 4), 4);
        assert_eq!(Module::raw_access_align(7, 16), 4);
        assert_eq!(Module::raw_access_align(15, 16), 16);
        assert_eq!(Module::raw_access_align(15, 8), 8);
        assert_eq!(Module::raw_access_align(15, 4), 4);
    }

    #[test]
    fn hoist_host_tables_keeps_user_cbv_offsets_and_annotate_in_sibling_branches() {
        // Models the exact `5e436c09d90ed218` exposure-metering diamond:
        // `t252` -> `packed_shift` -> sibling branches compute `add %shift, 64`
        // and call `rawBufferLoad(%cbv, %off64)`. Hoisting `add %shift, 64`
        // (or user `annotateHandle`) into the diamond LCA makes all sibling
        // `rawBufferLoad`s share identical SSA operands, triggering an NVIDIA
        // Blackwell DXIL->SASS miscompile. `hoist_host_tables` must leave
        // downstream user CBV offsets and user `annotateHandle` inside their
        // branches while still hoisting `t252` loads and uniform heap handles.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        let b0 = s.entry;
        let b_nan = s.m.new_block();
        let b_mid = s.m.new_block();
        let b_inf = s.m.new_block();
        let b_fin = s.m.new_block();
        let b_join = s.m.new_block();

        let h_tbl = s.root_srv_handle(SLOT_TABLES);
        let h_uav = s.root_uav_handle(0);
        let (c0, c4, c11, c16, c64, c255, vlim, mask_28, packed_slot) = (
            s.m.i32(0),
            s.m.i32(4),
            s.m.i32(11),
            s.m.i32(16),
            s.m.i32(64),
            s.m.i32(255),
            s.m.i32(999_999),
            s.m.i32(0x0fff_ffff),
            s.m.i32(606_783),
        );
        let (b_false, undef, mask1) = (s.m.bool(false), s.m.undef(s.t.i32), s.m.i8(1));
        let props_srv = s.m.aggregate(s.t.props, &[c11, c0]);

        let tid = s.op(b0, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[c0]);
        let r_tbl = s.raw_buffer_load_i32(b0, h_tbl, c0, 1, 4, true);
        let packed = s.m.extract(b0, r_tbl, 0);
        let is_packed = s.m.cmp(b0, pred::SLT, packed, c0);
        let slot_raw = s.m.bin(b0, Bin::And, packed, mask_28);
        let slot_sel = s.m.select(b0, is_packed, packed_slot, slot_raw);
        let shift_raw = s.m.bin(b0, Bin::Shl, packed, c4);
        let shift = s.m.select(b0, is_packed, shift_raw, c0);
        let clamped = s.op(b0, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[slot_sel, vlim]);
        let hh = s.op(
            b0,
            "createHandleFromHeap",
            Attr::ReadNone,
            s.t.handle,
            218,
            &[clamped, b_false, b_false],
        );
        let cond_nan = s.m.cmp(b0, pred::EQ, tid, c0);
        s.m.terminate(b0, Term::CondBr(cond_nan, b_nan, b_mid));

        // Arm 1 (NaN): `add %shift, 64` + user `annotateHandle(hh)` + `rawBufferLoad`
        let h_cbv_nan = s.op(b_nan, "annotateHandle", Attr::ReadNone, s.t.handle, 216, &[hh, props_srv]);
        let off_nan = s.m.bin(b_nan, Bin::Add, shift, c64);
        let r_nan = s.raw_buffer_load_i32(b_nan, h_cbv_nan, off_nan, 15, 16, true);
        let v_nan = s.m.extract(b_nan, r_nan, 2);
        s.m.terminate(b_nan, Term::Br(b_join));

        let cond_inf = s.m.cmp(b_mid, pred::EQ, tid, c255);
        s.m.terminate(b_mid, Term::CondBr(cond_inf, b_inf, b_fin));

        // Arm 2 (Inf): same `add %shift, 64` + user `annotateHandle(hh)` + `rawBufferLoad`
        let h_cbv_inf = s.op(b_inf, "annotateHandle", Attr::ReadNone, s.t.handle, 216, &[hh, props_srv]);
        let off_inf = s.m.bin(b_inf, Bin::Add, shift, c64);
        let r_inf = s.raw_buffer_load_i32(b_inf, h_cbv_inf, off_inf, 15, 16, true);
        let v_inf = s.m.extract(b_inf, r_inf, 2);
        s.m.terminate(b_inf, Term::Br(b_join));

        // Arm 3 (Finite): same `add %shift, 64` + user `annotateHandle(hh)` + `rawBufferLoad` + FMax-like op
        let h_cbv_fin = s.op(b_fin, "annotateHandle", Attr::ReadNone, s.t.handle, 216, &[hh, props_srv]);
        let off_fin = s.m.bin(b_fin, Bin::Add, shift, c64);
        let r_fin = s.raw_buffer_load_i32(b_fin, h_cbv_fin, off_fin, 15, 16, true);
        let v_fin_raw = s.m.extract(b_fin, r_fin, 2);
        let v_fin = s.m.bin(b_fin, Bin::Xor, v_fin_raw, c16);
        s.m.terminate(b_fin, Term::Br(b_join));

        let joined = s.m.phi(b_join, s.t.i32);
        s.m.set_phi(joined, vec![(v_nan, b_nan), (v_inf, b_inf), (v_fin, b_fin)]);
        s.op(
            b_join,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, joined, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b_join, Term::Ret);

        s.m.optimise(ALL);

        // `add %shift, 64` must NOT be hoisted into LCA block `b0`!
        let add64_in_b0 = s.m.blocks[b0].body.iter().any(|&id| {
            matches!(
                s.m.insts[id as usize].op,
                Op::Bin(Bin::Add, a, b)
                    if (a == shift && s.m.int_k(b) == Some((32, 64)))
                        || (b == shift && s.m.int_k(a) == Some((32, 64)))
            )
        });
        assert!(
            !add64_in_b0,
            "downstream user CBV offset `add %shift, 64` must NOT hoist into LCA block b0"
        );
        for (name, blk) in [("b_nan", b_nan), ("b_inf", b_inf), ("b_fin", b_fin)] {
            let has_add64 = s.m.blocks[blk].body.iter().any(|&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Bin(Bin::Add, a, b)
                        if (a == shift && s.m.int_k(b) == Some((32, 64)))
                            || (b == shift && s.m.int_k(a) == Some((32, 64)))
                )
            });
            assert!(has_add64, "sibling arm {name} must keep its own `add %shift, 64`");
            let has_ann = s.m.blocks[blk].body.iter().any(|&id| {
                matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(f, args)
                        if s.m.funcs[*f as usize].name == "dx.op.annotateHandle"
                            && args.get(1) == Some(&hh)
                )
            });
            assert!(has_ann, "sibling arm {name} must keep its own user `annotateHandle`");
        }
        let user_ann_in_b0 = s.m.blocks[b0].body.iter().any(|&id| {
            matches!(
                &s.m.insts[id as usize].op,
                Op::Call(f, args)
                    if s.m.funcs[*f as usize].name == "dx.op.annotateHandle"
                        && args.get(1) == Some(&hh)
            )
        });
        assert!(!user_ann_in_b0, "user `annotateHandle` must NOT hoist into LCA block b0");
    }

    #[test]
    fn eliminate_uniform_wave_read_first_keeps_post_divergent_loop_broadcast() {
        // Inside a divergent loop, `waveReadLaneFirst` returns the first
        // currently-active lane per iteration, so lanes exiting on different
        // iterations carry different values after reconvergence. A post-loop
        // `waveReadLaneFirst` on that value MUST NOT be eliminated.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.user_data = 4;
        s.flags |= crate::emit::shader::flags::WAVE_OPS;
        let b0 = s.entry;
        let b_hdr = s.m.new_block();
        let b_div = s.m.new_block();
        let b_exit = s.m.new_block();

        let h_uav = s.root_uav_handle(0);
        let (c0, c1, c4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let (undef, mask1) = (s.m.undef(s.t.i32), s.m.i8(1));

        let tid = s.op(b0, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[c0]);
        s.m.terminate(b0, Term::Br(b_hdr));

        let phi_i = s.m.phi(b_hdr, s.t.i32);
        let cont = s.m.cmp(b_hdr, pred::IULT, phi_i, tid);
        s.m.terminate(b_hdr, Term::CondBr(cont, b_div, b_exit));

        // Divergent block: lanes drop out on different iterations.
        let div_val = s.m.bin(b_div, Bin::Add, tid, phi_i);
        let div_wrlf = s.op(
            b_div,
            "waveReadLaneFirst.i32",
            Attr::ReadOnly,
            s.t.i32,
            118,
            &[div_val],
        );
        let next_i = s.m.bin(b_div, Bin::Add, phi_i, c1);
        let more = s.m.cmp(b_div, pred::IULT, next_i, tid);
        s.m.set_phi(phi_i, vec![(c0, b0), (next_i, b_div)]);

        // Reconverged post-loop exit reached directly from `b_div` (no phi):
        // lanes exiting `b_div` on different iterations carry distinct values
        // of `div_wrlf`, so the post-loop `waveReadLaneFirst(div_wrlf)` must stay.
        let b_after = s.m.new_block();
        let b_done = s.m.new_block();
        s.m.terminate(b_div, Term::CondBr(more, b_hdr, b_after));
        let post_direct = s.op(
            b_after,
            "waveReadLaneFirst.i32",
            Attr::ReadOnly,
            s.t.i32,
            118,
            &[div_wrlf],
        );
        s.m.terminate(b_after, Term::Br(b_done));
        s.m.terminate(b_exit, Term::Br(b_done));
        let out_phi = s.m.phi(b_done, s.t.i32);
        s.m.set_phi(out_phi, vec![(c0, b_exit), (post_direct, b_after)]);
        s.op(
            b_done,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, out_phi, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b_done, Term::Ret);

        s.m.optimise(ALL);

        let wrlf_count = s
            .m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter(|&&id| {
                matches!(
                    s.m.insts[id as usize].op,
                    Op::Call(f, _) if s.m.funcs[f as usize].name == "dx.op.waveReadLaneFirst.i32"
                )
            })
            .count();
        assert_eq!(
            wrlf_count, 2,
            "waveReadLaneFirst inside a divergent loop must NOT be treated as globally wave-uniform (post-loop broadcast must remain)"
        );
    }

    fn test_int(m: &Module, v: V) -> Option<i64> {
        match v {
            V::Const(c) => match m.consts[c as usize].1 {
                Const::Int(n) => Some(n),
                _ => None,
            },
            _ => None,
        }
    }

    #[test]
    fn inst_key_hash_eq_contract_all_cmp_preds() {
        let Kit { mut m, b, reads, .. } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let a = m.call(b, reads, vec![one, one]);
        let c = m.call(b, reads, vec![two, two]);
        let preds: Vec<u8> = (1..=14).chain(pred::EQ..=pred::SLE).collect();
        let mut ids = Vec::new();
        for &p in &preds {
            for (x, y) in [(a, c), (c, a), (a, a)] {
                let V::Inst(id) = m.cmp(b, p, x, y) else { unreachable!() };
                ids.push(id);
            }
        }
        let hashes: Vec<u64> = ids
            .iter()
            .map(|&id| inst_key_hash(&m.insts, &m.types, id).expect("cmp keyable"))
            .collect();
        for (i_idx, &id1) in ids.iter().enumerate() {
            for (j_idx, &id2) in ids.iter().enumerate() {
                if inst_key_eq(&m.insts, &m.types, id1, id2) {
                    assert_eq!(
                        hashes[i_idx], hashes[j_idx],
                        "hash mismatch for equal cmp instructions {id1} and {id2}"
                    );
                }
            }
        }
    }

    #[test]
    fn facts_float_else_arm_keeps_ordered_ge() {
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);
        let cond = m.cmp(b, pred::OLT, fx, fy);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(cond, then, other));
        m.terminate(join, Term::Ret);

        // `then`: `fx <o fy` holds -> `fy >o fx` is true, `fx >=u fy` is false.
        let t_ogt = m.cmp(then, pred::OGT, fy, fx);
        let t_uge = m.cmp(then, pred::UGE, fx, fy);
        let s_t1 = m.select(then, t_ogt, x, y);
        let s_t2 = m.select(then, t_uge, x, y);
        m.call(then, writes, vec![s_t1, s_t2]);
        m.terminate(then, Term::Br(join));

        // `other`: `!(fx <o fy)` does NOT imply `fx >=o fy` (both false on NaN!),
        // so `OGE(fx, fy)` MUST remain; `UGE(fx, fy)` and `ULE(fy, fx)` fold true,
        // `OGT(fy, fx)` folds false.
        let o_oge = m.cmp(other, pred::OGE, fx, fy);
        let o_uge = m.cmp(other, pred::UGE, fx, fy);
        let o_ule = m.cmp(other, pred::ULE, fy, fx);
        let o_ogt = m.cmp(other, pred::OGT, fy, fx);
        let s_keep = m.select(other, o_oge, x, y);
        let s_uge = m.select(other, o_uge, x, y);
        let s_ule = m.select(other, o_ule, x, y);
        let s_ogt = m.select(other, o_ogt, x, y);
        m.call(other, writes, vec![s_keep, s_uge]);
        m.call(other, writes, vec![s_ule, s_ogt]);
        m.terminate(other, Term::Br(join));

        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, y]]);
        assert_eq!(stores(&m, other), [[s_keep, x], [x, y]]);
        let V::Inst(oge_id) = o_oge else { unreachable!() };
        assert!(m.blocks[other].body.contains(&oge_id));
        m.write();
    }

    #[test]
    fn facts_symmetric_eq_ord_flipped() {
        // Integer `EQ` / `NE` and float `OEQ` / `UNE` plus `ORD` / `UNO`.
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        let ceq = m.cmp(b, pred::EQ, x, y);
        let (t1, e1, mid) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(ceq, t1, e1));
        let t_eq = m.cmp(t1, pred::EQ, y, x);
        let t_ne = m.cmp(t1, pred::NE, y, x);
        let s1 = m.select(t1, t_eq, x, y);
        let s2 = m.select(t1, t_ne, x, y);
        m.call(t1, writes, vec![s1, s2]);
        m.terminate(t1, Term::Br(mid));
        let e_ne = m.cmp(e1, pred::NE, y, x);
        let e_eq = m.cmp(e1, pred::EQ, y, x);
        let s3 = m.select(e1, e_ne, x, y);
        let s4 = m.select(e1, e_eq, x, y);
        m.call(e1, writes, vec![s3, s4]);
        m.terminate(e1, Term::Br(mid));

        let foeq = m.cmp(mid, pred::OEQ, fx, fy);
        let (t2, e2, mid2) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(mid, Term::CondBr(foeq, t2, e2));
        let ft_eq = m.cmp(t2, pred::OEQ, fy, fx);
        let ft_une = m.cmp(t2, pred::UNE, fy, fx);
        let fs1 = m.select(t2, ft_eq, x, y);
        let fs2 = m.select(t2, ft_une, x, y);
        m.call(t2, writes, vec![fs1, fs2]);
        m.terminate(t2, Term::Br(mid2));
        let fe_une = m.cmp(e2, pred::UNE, fy, fx);
        let fe_oeq = m.cmp(e2, pred::OEQ, fy, fx);
        let fs3 = m.select(e2, fe_une, x, y);
        let fs4 = m.select(e2, fe_oeq, x, y);
        m.call(e2, writes, vec![fs3, fs4]);
        m.terminate(e2, Term::Br(mid2));

        let cord = m.cmp(mid2, pred::ORD, fx, fy);
        let (t3, e3, exit) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(mid2, Term::CondBr(cord, t3, e3));
        let t_ord = m.cmp(t3, pred::ORD, fy, fx);
        let t_uno = m.cmp(t3, pred::UNO, fy, fx);
        let os1 = m.select(t3, t_ord, x, y);
        let os2 = m.select(t3, t_uno, x, y);
        m.call(t3, writes, vec![os1, os2]);
        m.terminate(t3, Term::Br(exit));
        let e_uno = m.cmp(e3, pred::UNO, fy, fx);
        let e_ord = m.cmp(e3, pred::ORD, fy, fx);
        let os3 = m.select(e3, e_uno, x, y);
        let os4 = m.select(e3, e_ord, x, y);
        m.call(e3, writes, vec![os3, os4]);
        m.terminate(e3, Term::Br(exit));
        m.terminate(exit, Term::Ret);

        m.optimise(FOLD | FACTS | DEAD);
        for blk in [t1, e1, t2, e2, t3, e3] {
            assert_eq!(stores(&m, blk), [[x, y]], "block {blk} failed symmetric facts");
        }
        m.write();
    }

    #[test]
    fn facts_signed_unsigned_not_conflated() {
        let Diamond { k: Kit { mut m, writes, .. }, x, y, then, other } = diamond();
        let sgt = m.cmp(then, pred::SGT, y, x);
        let s = m.select(then, sgt, x, y);
        m.call(then, writes, vec![s, x]);
        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[s, x]], "unsigned branch must not fold signed SGT");
        let _ = other;
        m.write();
    }

    #[test]
    fn facts_through_and_or_xor_flipped() {
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);
        let tr = m.bool(true);

        let ci = m.cmp(b, pred::IULT, x, y);
        let cf = m.cmp(b, pred::OLT, fx, fy);
        let conj = m.bin(b, Bin::And, ci, cf);
        let (then_and, next1, join1) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(conj, then_and, next1));
        let ci_flip = m.cmp(then_and, pred::IUGT, y, x);
        let cf_flip = m.cmp(then_and, pred::OGT, fy, fx);
        let ci_neg = m.cmp(then_and, pred::IULE, y, x);
        let cf_neg = m.cmp(then_and, pred::ULE, fy, fx);
        let sa1 = m.select(then_and, ci_flip, x, y);
        let sa2 = m.select(then_and, cf_flip, x, y);
        let sa3 = m.select(then_and, ci_neg, x, y);
        let sa4 = m.select(then_and, cf_neg, x, y);
        m.call(then_and, writes, vec![sa1, sa2]);
        m.call(then_and, writes, vec![sa3, sa4]);
        m.terminate(then_and, Term::Br(join1));

        let disj = m.bin(next1, Bin::Or, ci, cf);
        let (then_or, else_or) = (m.new_block(), m.new_block());
        m.terminate(next1, Term::CondBr(disj, then_or, else_or));
        m.terminate(then_or, Term::Br(join1));
        let ci_le = m.cmp(else_or, pred::IULE, y, x);
        let cf_ule = m.cmp(else_or, pred::ULE, fy, fx);
        let ci_pos = m.cmp(else_or, pred::IUGT, y, x);
        let cf_pos = m.cmp(else_or, pred::OGT, fy, fx);
        let so1 = m.select(else_or, ci_le, x, y);
        let so2 = m.select(else_or, cf_ule, x, y);
        let so3 = m.select(else_or, ci_pos, x, y);
        let so4 = m.select(else_or, cf_pos, x, y);
        m.call(else_or, writes, vec![so1, so2]);
        m.call(else_or, writes, vec![so3, so4]);
        m.terminate(else_or, Term::Br(join1));

        let inv = m.bin(join1, Bin::Xor, ci, tr);
        let (t_xor, e_xor, exit) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(join1, Term::CondBr(inv, t_xor, e_xor));
        let x_le = m.cmp(t_xor, pred::IULE, y, x);
        let x_gt = m.cmp(t_xor, pred::IUGT, y, x);
        let stx1 = m.select(t_xor, x_le, x, y);
        let stx2 = m.select(t_xor, x_gt, x, y);
        m.call(t_xor, writes, vec![stx1, stx2]);
        m.terminate(t_xor, Term::Br(exit));
        let e_gt = m.cmp(e_xor, pred::IUGT, y, x);
        let e_le = m.cmp(e_xor, pred::IULE, y, x);
        let sex1 = m.select(e_xor, e_gt, x, y);
        let sex2 = m.select(e_xor, e_le, x, y);
        m.call(e_xor, writes, vec![sex1, sex2]);
        m.terminate(e_xor, Term::Br(exit));
        m.terminate(exit, Term::Ret);

        m.optimise(FOLD | FACTS | DEAD);
        assert_eq!(stores(&m, then_and), [[x, x], [y, y]]);
        assert_eq!(stores(&m, else_or), [[x, x], [y, y]]);
        assert_eq!(stores(&m, t_xor), [[x, y]]);
        assert_eq!(stores(&m, e_xor), [[x, y]]);
        m.write();
    }

    #[test]
    fn facts_learn_resolves_replaced_operands() {
        let Kit { mut m, b, reads, writes } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let x_dup = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x_dup, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let t_cmp = m.cmp(then, pred::IUGT, y, x);
        let s_then = m.select(then, t_cmp, x, y);
        m.call(then, writes, vec![s_then, x]);
        m.terminate(then, Term::Br(join));
        let o_cmp = m.cmp(other, pred::IULE, y, x);
        let s_other = m.select(other, o_cmp, x, y);
        m.call(other, writes, vec![s_other, x]);
        m.terminate(other, Term::Br(join));
        m.terminate(join, Term::Ret);

        m.optimise(FOLD | LOADS | FACTS | DEAD);
        assert_eq!(stores(&m, then), [[x, x]]);
        assert_eq!(stores(&m, other), [[x, x]]);
        m.write();
    }

    #[test]
    fn reuse_rejects_wrong_flips() {
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        let c_ogt = m.cmp(b, pred::OGT, fx, fy);
        let c_ult = m.cmp(b, pred::ULT, fy, fx);
        let c_olt = m.cmp(b, pred::OLT, fx, fy);
        let c_iugt = m.cmp(b, pred::IUGT, x, y);
        let c_sgt = m.cmp(b, pred::SGT, x, y);
        let s1 = m.select(b, c_ogt, x, y);
        let s2 = m.select(b, c_ult, x, y);
        let s3 = m.select(b, c_olt, x, y);
        let s4 = m.select(b, c_iugt, x, y);
        let s5 = m.select(b, c_sgt, x, y);
        m.call(b, writes, vec![s1, s2]);
        m.call(b, writes, vec![s3, s4]);
        m.call(b, writes, vec![s5, x]);
        m.terminate(b, Term::Ret);

        m.optimise(REUSE | DEAD);
        let cmp_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(cmp_count, 5, "distinct compare variants must not merge");
        m.write();
    }

    #[test]
    fn reuse_symmetric_const_operand_order() {
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let one = m.i32(1);
        let k42 = m.i32(42);
        let fk42 = m.f32(42.0f32.to_bits());
        let x = m.call(b, reads, vec![one, one]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);

        let e1 = m.cmp(b, pred::EQ, k42, x);
        let e2 = m.cmp(b, pred::EQ, x, k42);
        let fe1 = m.cmp(b, pred::OEQ, fk42, fx);
        let fe2 = m.cmp(b, pred::OEQ, fx, fk42);
        let s1 = m.select(b, e1, x, one);
        let s2 = m.select(b, e2, x, one);
        let s3 = m.select(b, fe1, x, one);
        let s4 = m.select(b, fe2, x, one);
        m.call(b, writes, vec![s1, s2]);
        m.call(b, writes, vec![s3, s4]);
        m.terminate(b, Term::Ret);

        m.optimise(REUSE | DEAD);
        let cmp_count = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(cmp_count, 2, "symmetric const/inst EQ and OEQ pairs must merge");
        m.write();
    }

    #[test]
    fn fold_float_self_cmp_untouched() {
        let Kit { mut m, b, reads, writes } = kit();
        let f32t = m.float();
        let (one, two) = (m.i32(1), m.i32(2));
        let a = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let fa = m.cast(b, Cast::Bitcast, a, f32t);

        let i_self = m.cmp(b, pred::EQ, a, a);
        let f_oeq = m.cmp(b, pred::OEQ, fa, fa);
        let f_olt = m.cmp(b, pred::OLT, fa, fa);
        let s_i = m.select(b, i_self, a, y);
        let s_oeq = m.select(b, f_oeq, a, y);
        let s_olt = m.select(b, f_olt, a, y);
        m.call(b, writes, vec![s_i, s_oeq]);
        m.call(b, writes, vec![s_olt, y]);
        m.terminate(b, Term::Ret);

        m.optimise(FOLD | DEAD);
        assert_eq!(stores(&m, b), [[a, s_oeq], [s_olt, y]]);
        m.write();
    }

    #[test]
    fn canonical_reuse_ab_reduces_live_flipped_compares_and_inst_count() {
        let build = || {
            let Kit { mut m, b, reads, writes } = kit();
            let f32t = m.float();
            let (one, two) = (m.i32(1), m.i32(2));
            let a = m.call(b, reads, vec![one, one]);
            let y = m.call(b, reads, vec![two, two]);
            let fa = m.cast(b, Cast::Bitcast, a, f32t);
            let fy = m.cast(b, Cast::Bitcast, y, f32t);

            // Both sides of each equivalent reversed pair (`a < b` vs `b > a`)
            // are consumed by distinct live selects so `DEAD` alone keeps all 8.
            let pairs = [
                (m.cmp(b, pred::SLT, a, y), m.cmp(b, pred::SGT, y, a)),
                (m.cmp(b, pred::IULE, a, y), m.cmp(b, pred::IUGE, y, a)),
                (m.cmp(b, pred::OLT, fa, fy), m.cmp(b, pred::OGT, fy, fa)),
                (m.cmp(b, pred::ULE, fa, fy), m.cmp(b, pred::UGE, fy, fa)),
            ];
            let mut kept = Vec::with_capacity(pairs.len());
            for (c1, c2) in pairs {
                let s1 = m.select(b, c1, a, y);
                let s2 = m.select(b, c2, y, a);
                m.call(b, writes, vec![s1, s2]);
                kept.push(c1);
            }
            m.terminate(b, Term::Ret);
            (m, b, kept)
        };

        let cmp_count = |m: &Module, b: usize| {
            m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(m.insts[id as usize].op, Op::Cmp(..)))
                .count()
        };

        let (mut baseline, b_base, _) = build();
        baseline.optimise(DEAD);
        let base_cmps = cmp_count(&baseline, b_base);
        let base_insts = baseline.blocks[b_base].body.len();
        let base_bytes = baseline.write().len();

        let (mut optimized, b_opt, kept) = build();
        optimized.optimise(REUSE | DEAD);
        let opt_cmps = cmp_count(&optimized, b_opt);
        let opt_insts = optimized.blocks[b_opt].body.len();
        let opt_bytes = optimized.write().len();

        assert_eq!(base_cmps, 8);
        assert_eq!(opt_cmps, 4, "all 4 reversed live compare pairs must deduplicate");
        assert_eq!(
            opt_insts,
            base_insts - 4,
            "deduplicating 4 live reversed compares must remove 4 instructions"
        );
        assert!(
            opt_bytes < base_bytes,
            "deduplicated bitcode ({opt_bytes} B) must be smaller than baseline ({base_bytes} B)"
        );

        let select_conds: Vec<V> = optimized.blocks[b_opt]
            .body
            .iter()
            .filter_map(|&id| match optimized.insts[id as usize].op {
                Op::Select(c, _, _) => Some(c),
                _ => None,
            })
            .collect();
        let expected: Vec<V> = kept.into_iter().flat_map(|c| [c, c]).collect();
        assert_eq!(select_conds, expected);
    }

    #[test]
    fn hoist_lifts_sibling_handles_to_their_dominator_and_keeps_the_rest() {
        let Diamond {
            k: Kit {
                mut m,
                b: entry,
                writes,
                ..
            },
            x,
            y,
            then,
            other,
        } = diamond();
        let h = heap_fns(&mut m);
        let (row0, row1, row2, off) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4));
        let slot = m.i32(0);

        // The same uniform handle in both branches: one, in `entry`.
        let [r1, sum1, idx1, h1, a1] = heap_handle(&mut m, &h, then, row0, writes);
        let [r2, sum2, idx2, h2, a2] = heap_handle(&mut m, &h, other, row0, writes);
        // Handles of different rows: one of each, so each stays.
        let [r_one, .., h_one, _] = heap_handle(&mut m, &h, then, row1, writes);
        let [r_two, .., h_two, _] = heap_handle(&mut m, &h, other, row2, writes);
        // A non-uniform handle of the same index stays.
        let h_nu = m.call(then, h.heap, vec![h.op_heap, idx1, h.no, h.yes]);
        m.call(then, writes, vec![h_nu, off]);
        // A constant buffer row at a dynamic index, and a division (it
        // can trap on a divisor the branch excluded), stay in both.
        let mut stays = Vec::new();
        for b in [then, other] {
            let dyn_row = m.call(b, h.cb, vec![h.op_cb, slot, x]);
            let h_dyn = m.call(b, h.heap, vec![h.op_heap, dyn_row, h.no, h.no]);
            m.call(b, writes, vec![h_dyn, off]);
            let q = m.bin(b, Bin::UDiv, x, y);
            let h_div = m.call(b, h.heap, vec![h.op_heap, q, h.no, h.no]);
            m.call(b, writes, vec![h_div, off]);
            stays.extend([(dyn_row, b), (h_dyn, b), (q, b), (h_div, b)]);
        }

        let before = written(&m);
        m.optimise(HOIST | REUSE | DEAD);
        let shared = stores(&m, then)[0][0];
        assert_eq!(shared, stores(&m, other)[0][0], "both branches store one handle");
        assert!(shared == a1 || shared == a2);
        for v in [r1, sum1, idx1, h1, a1, r2, sum2, idx2, h2, a2] {
            assert!(home(&m, v).is_none_or(|b| b == entry), "{v:?} must leave the branch");
        }
        assert_eq!(home(&m, shared), Some(entry));
        assert_eq!(home(&m, r_one), Some(entry));
        assert_eq!(home(&m, h_one), Some(then));
        assert_eq!(home(&m, r_two), Some(entry));
        assert_eq!(home(&m, h_two), Some(other));
        assert_eq!(home(&m, h_nu), Some(then));
        for (v, b) in stays {
            assert_eq!(home(&m, v), Some(b), "{v:?} must stay in its branch");
        }
        // The second copy of the row read, sum, clamp, handle, annotation.
        assert_eq!(written(&m), before - 5);
        m.write();
    }

    #[test]
    fn hoist_lifts_loop_invariant_handles_and_keeps_varying_ones() {
        let mut k = kit();
        let (head, count) = counted(&mut k.m, k.b);
        let h = heap_fns(&mut k.m);
        let (row, off) = (k.m.i32(4), k.m.i32(4));
        // Made from a constant buffer row alone: out of the loop.
        let chain = heap_handle(&mut k.m, &h, head, row, k.writes);
        // Indexed by the loop's counter: stays.
        let h_count = k.m.call(head, h.heap, vec![h.op_heap, count, h.no, h.no]);
        k.m.call(head, k.writes, vec![h_count, off]);
        // Indexed by a buffer read after a store in the loop: stays (the
        // read is not moved over the store, nor out of the loop).
        k.m.call(head, k.writes, vec![off, off]);
        let read = k.m.call(head, k.reads, vec![off, off]);
        let h_read = k.m.call(head, h.heap, vec![h.op_heap, read, h.no, h.no]);
        k.m.call(head, k.writes, vec![h_read, off]);
        // A shift by an amount not known to be below the width: stays.
        let shifted = k.m.bin(head, Bin::Shl, chain[1], count);
        let h_shift = k.m.call(head, h.heap, vec![h.op_heap, shifted, h.no, h.no]);
        k.m.call(head, k.writes, vec![h_shift, off]);

        k.m.optimise(HOIST);
        for v in chain {
            assert_eq!(home(&k.m, v), Some(k.b), "{v:?} must leave the loop");
        }
        for v in [h_count, read, h_read, shifted, h_shift] {
            assert_eq!(home(&k.m, v), Some(head), "{v:?} must stay in the loop");
        }
        k.m.write();
    }

    #[test]
    fn hoist_keeps_handles_whose_index_a_branch_makes() {
        let Diamond {
            k: Kit {
                mut m, reads, writes, ..
            },
            x,
            y,
            then,
            other,
        } = diamond();
        let h = heap_fns(&mut m);
        let (row, off) = (m.i32(3), m.i32(4));
        // One copy below one branch: no loop to leave, no copy to share.
        let single = heap_handle(&mut m, &h, then, row, writes);
        let mut stays = Vec::new();
        for b in [then, other] {
            // A buffer read after a store in each branch: alike, but two
            // values, each made below its branch.
            m.call(b, writes, vec![off, off]);
            let read = m.call(b, reads, vec![off, off]);
            let h_read = m.call(b, h.heap, vec![h.op_heap, read, h.no, h.no]);
            m.call(b, writes, vec![h_read, off]);
            // A select (a guarded register write) in each branch.
            let c = m.cmp(b, pred::IULT, x, y);
            let sel = m.select(b, c, x, y);
            let h_sel = m.call(b, h.heap, vec![h.op_heap, sel, h.no, h.no]);
            m.call(b, writes, vec![h_sel, off]);
            stays.extend([(read, b), (h_read, b), (sel, b), (h_sel, b)]);
        }

        m.optimise(HOIST | REUSE | DEAD);
        assert_eq!(home(&m, single[0]), Some(0));
        for v in single.into_iter().skip(1) {
            assert_eq!(home(&m, v), Some(then), "{v:?} must stay in its branch");
        }
        for (v, b) in stays {
            assert_eq!(home(&m, v), Some(b), "{v:?} must stay in its branch");
        }
        m.write();
    }

    #[test]
    fn hoist_keeps_cbv_load_below_a_loop_entry_guard() {
        let Kit { mut m, b: entry, reads, writes } = kit();
        let h = heap_fns(&mut m);
        let zero = m.i32(0);
        let x = m.call(entry, reads, vec![zero, zero]);
        let cbv = m.call(entry, h.heap, vec![h.op_heap, x, h.no, h.no]);
        let (header, body, exit) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(entry, Term::Br(header));
        let condition = m.cmp(header, pred::IULT, x, zero);
        m.terminate(header, Term::CondBr(condition, body, exit));
        let row = m.call(body, h.cb, vec![h.op_cb, cbv, zero]);
        let derived = m.call(body, h.heap, vec![h.op_heap, row, h.no, h.no]);
        m.call(body, writes, vec![derived, zero]);
        m.terminate(body, Term::Br(header));
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);
        assert_eq!(home(&m, row), Some(body), "CBV access must remain below its entry guard");
        assert_eq!(home(&m, derived), Some(body));
        m.write();
    }

    #[test]
    fn hoist_bounds_shared_index_signatures_across_handles() {
        let Diamond { k: Kit { mut m, .. }, x, then, .. } = diamond();
        let h = heap_fns(&mut m);
        let mut index = x;
        let mut handles = Vec::new();
        for _ in 0..48 {
            index = m.bin(then, Bin::Add, index, index);
            let V::Inst(handle) = m.call(then, h.heap, vec![h.op_heap, index, h.no, h.no]) else {
                panic!("expected a handle instruction");
            };
            handles.push(handle);
        }
        let mut memo = vec![None; m.insts.len()];
        let mut skipped = 0;
        for handle in handles {
            if let Some(sig) = m.inst_handle_sig(handle, 16, &mut memo) {
                assert!(sig.nodes() <= 256, "shared index expanded beyond the signature budget");
            } else {
                skipped += 1;
            }
        }
        assert!(skipped > 0, "oversized index signatures must be skipped");
    }

    #[test]
    fn hoist_is_bit_128_and_127_runs_every_other_pass() {
        assert_eq!(HOIST, 128);
        assert_eq!((DEAD | FOLD | REUSE | FACTS | LOADS | FIRST | FIXED) & HOIST, 0);
        assert_eq!(MODULE & HOIST, HOIST);
        assert_eq!(DEFAULT, 127);
        assert_eq!(ALL, 1023);
        assert_eq!(crate::emit::parse_shader_opt(None), DEFAULT);
        assert_eq!(crate::emit::parse_shader_opt(Some("invalid")), DEFAULT);
        assert_eq!(crate::emit::parse_shader_opt(Some("127")), DEFAULT);
        assert_eq!(crate::emit::parse_shader_opt(Some("0x80")), HOIST);

        // The module `Shader::finish` optimises, by `LARP_SHADER_OPT`.
        let build = || {
            let mut k = kit();
            let (head, _) = counted(&mut k.m, k.b);
            let h = heap_fns(&mut k.m);
            let row = k.m.i32(4);
            let chain = heap_handle(&mut k.m, &h, head, row, k.writes);
            (k, head, chain)
        };
        let (mut k, head, chain) = build();
        k.m.optimise(crate::emit::parse_shader_opt(Some("127")) & MODULE);
        assert_eq!(home(&k.m, chain[0]), Some(k.b));
        for v in chain.into_iter().skip(1) {
            assert_eq!(home(&k.m, v), Some(head), "{v:?} must stay with 127");
        }
        let without = k.m.write();

        let (mut k, _, chain) = build();
        k.m.optimise(crate::emit::parse_shader_opt(Some("255")) & MODULE);
        for v in chain {
            assert_eq!(home(&k.m, v), Some(k.b), "{v:?} must leave the loop when explicitly enabled");
        }
        assert_ne!(k.m.write(), without);
    }

    fn select_operands(m: &Module, v: V) -> Option<(V, V, V)> {
        let V::Inst(i) = v else { return None };
        match m.insts.get(i as usize)?.op {
            Op::Select(c, t, f) => Some((c, t, f)),
            _ => None,
        }
    }

    #[test]
    fn track9b2_per_input_quad_tainted_sink_pure_inputs() {
        // Build a PS-like module with two `loadInput.f32` calls in block 0:
        // - `in_uv` feeds `dx.op.sample.f32` in `b_then` -> quad-tainted, MUST stay in block 0.
        // - `in_color` feeds only pure ALU + `storeOutput.f32` in `b_then` -> untainted, MUST sink to `b_then`.
        let build = |b0_discard: bool| -> (Module, usize, usize) {
            let mut s = crate::emit::shader::Shader::new(true);
            let b0 = s.entry;
            let b_then = s.m.new_block();
            let b_else = s.m.new_block();
            let b_join = s.m.new_block();
            let (c0, c1, c4, i8_0) = (s.m.i32(0), s.m.i32(1), s.m.i32(4), s.m.i8(0));
            let undef_i = s.m.undef(s.t.i32);
            let undef_f = s.m.undef(s.t.f32);
            let h_srv = s.root_srv_handle(0);
            let h_smp = s.root_srv_handle(1);

            let in_uv = s.op(
                b0,
                "loadInput.f32",
                Attr::ReadNone,
                s.t.f32,
                4,
                &[c0, c0, i8_0, undef_i],
            );
            let in_color = s.op(
                b0,
                "loadInput.f32",
                Attr::ReadNone,
                s.t.f32,
                4,
                &[c1, c0, i8_0, undef_i],
            );
            let mask1 = s.m.i8(1);
            let cond_ld = s.op(
                b0,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                s.t.res_ret_i32,
                139,
                &[h_srv, c0, undef_i, mask1, c4],
            );
            let cond_w = s.m.extract(b0, cond_ld, 0);
            let cond = s.m.cmp(b0, pred::NE, cond_w, c0);
            if b0_discard {
                let dcond = s.m.cmp(b0, pred::EQ, cond_w, c1);
                s.op(b0, "discard", Attr::NoUnwind, s.t.void, 82, &[dcond]);
            }
            s.m.terminate(b0, Term::CondBr(cond, b_then, b_else));

            let half_f = s.m.f32(0.5f32.to_bits());
            let uv_off = s.m.bin(b_then, Bin::Add, in_uv, half_f);
            let smp = s.op(
                b_then,
                "sample.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                60,
                &[h_srv, h_smp, uv_off, uv_off, undef_f, undef_f, undef_i, undef_i, undef_i, undef_f],
            );
            let smp_r = s.m.extract(b_then, smp, 0);
            let tinted = s.m.bin(b_then, Bin::Add, smp_r, in_color);
            s.m.terminate(b_then, Term::Br(b_join));

            s.m.terminate(b_else, Term::Br(b_join));

            let out = s.m.phi(b_join, s.t.f32);
            let zero_f = s.m.f32(0.0f32.to_bits());
            s.m.set_phi(out, vec![(tinted, b_then), (zero_f, b_else)]);
            s.op(
                b_join,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[c0, c0, i8_0, out],
            );
            s.m.terminate(b_join, Term::Ret);
            s.m.optimise(ALL);
            (s.m, b0, b_then)
        };

        let find_load_input_block = |m: &Module, input_id: u32| -> Option<usize> {
            for (bi, blk) in m.blocks.iter().enumerate() {
                for &id in &blk.body {
                    if let Op::Call(f, args) = &m.insts[id as usize].op
                        && m.funcs[*f as usize].name == "dx.op.loadInput.f32"
                        && test_int(m, args[1]) == Some(i64::from(input_id))
                    {
                        return Some(bi);
                    }
                }
            }
            None
        };

        let (m, b0, _b_then) = build(false);
        assert_eq!(
            find_load_input_block(&m, 0),
            Some(b0),
            "loadInput feeding sample.f32 must stay pinned in block 0"
        );
        assert_eq!(
            find_load_input_block(&m, 1),
            Some(b0),
            "all loadInput calls in a quad-sensitive PS must stay pinned in block 0 (Blotch #1 invariant)"
        );

        let (m_disc, b0_d, _) = build(true);
        assert_eq!(
            find_load_input_block(&m_disc, 0),
            Some(b0_d),
            "quad-tainted loadInput must stay in block 0 with block-0 discard"
        );
        assert_eq!(
            find_load_input_block(&m_disc, 1),
            Some(b0_d),
            "untainted loadInput must NOT sink past block-0 discard"
        );
    }

    #[test]
    fn track9b2_coalesce_raw_stores_and_flush_invariants() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_uav = s.root_uav_handle(0);
        let h_srv = s.root_srv_handle(1);
        let (c0, c4, c8, c12, c16, c20, c24, c28) = (
            s.m.i32(0), s.m.i32(4), s.m.i32(8), s.m.i32(12),
            s.m.i32(16), s.m.i32(20), s.m.i32(24), s.m.i32(28),
        );
        let (undef, mask1) = (s.m.undef(s.t.i32), s.m.i8(1));
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[c0]);
        let c5 = s.m.i32(5);
        let base = s.m.bin(b, Bin::Shl, tid, c5); // 32-byte aligned base

        // 4 contiguous scalar stores at base + {0, 4, 8, 12} -> 1 store mask=15, align=16.
        for (i, off) in [c0, c4, c8, c12].into_iter().enumerate() {
            let addr = s.m.bin(b, Bin::Add, base, off);
            let k = s.m.i32(i as u32 + 1);
            let val = s.m.bin(b, Bin::Add, tid, k);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, addr, undef, val, undef, undef, undef, mask1, c4],
            );
        }
        // Intervening read flushes! Next 2 stores at base + {16, 20} -> mask=3, align=8 (never 16!).
        let rd = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            s.t.res_ret_i32,
            139,
            &[h_srv, c0, undef, mask1, c4],
        );
        let rdv = s.m.extract(b, rd, 0);
        for (i, off) in [c16, c20].into_iter().enumerate() {
            let addr = s.m.bin(b, Bin::Add, base, off);
            let k = s.m.i32(i as u32);
            let val = s.m.bin(b, Bin::Add, rdv, k);
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, addr, undef, val, undef, undef, undef, mask1, c4],
            );
        }
        // Intervening read separates base+20 from base+24; then lane op separates base+24 from base+28.
        let rd2 = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            s.t.res_ret_i32,
            139,
            &[h_srv, c4, undef, mask1, c4],
        );
        let rdv2 = s.m.extract(b, rd2, 0);
        let a24 = s.m.bin(b, Bin::Add, base, c24);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, a24, undef, rdv2, undef, undef, undef, mask1, c4],
        );
        let fl = s.op(b, "waveReadLaneFirst.i32", Attr::ReadOnly, s.t.i32, 118, &[rdv2]);
        let a28 = s.m.bin(b, Bin::Add, base, c28);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, a28, undef, fl, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);

        let raw_stores: Vec<(u8, u32)> = s
            .m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.rawBufferStore.i32" => {
                    let mask = test_int(&s.m, args[8])? as u8;
                    let align = test_int(&s.m, args[9])? as u32;
                    Some((mask, align))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            raw_stores,
            vec![(15, 16), (3, 8), (1, 4), (1, 4)],
            "expected merged mask=15(align 16), flushed mask=3(align 8), and lane-separated mask=1(align 4) stores"
        );
    }

    #[test]
    fn track9b2_non_scalar_load_coalescing_t253_bounds_and_dead_lane_narrowing() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_t253 = s.root_srv_handle(SLOT_SHIFTS);
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(0);
        let (c0, c4, c8, c16, c24) = (
            s.m.i32(0), s.m.i32(4), s.m.i32(8), s.m.i32(16), s.m.i32(24),
        );
        let (undef, mask1, mask3, mask15) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i8(3), s.m.i8(15));
        let cap = s.m.i32(0x7fff_ffc0);

        // 1. `t253` shift bounds (`max <= 128`, `align >= 4`) + bounded unaligned base
        //    `hoist_base_chain_umin` + non-scalar `3 + 3 -> 15` coalescing.
        let tid = s.op(b, "threadIdInGroup.i32", Attr::ReadNone, s.t.i32, 95, &[c0]);
        let t253_ld = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            s.t.res_ret_i32,
            139,
            &[h_t253, c0, undef, mask1, c4],
        );
        let shift = s.m.extract(b, t253_ld, 0);
        assert!(s.m.known_u32_max(shift, 12) <= 128, "t253 shift max must be <= 128");
        assert!(s.m.known_align(shift, 12) >= 4, "t253 shift align must be >= 4");

        // Unaligned base (tid * 4 -> align 4, not 16) + clamped shift at delta=0 (mask=3) and delta=8 (mask=3).
        let c2 = s.m.i32(2);
        let base = s.m.bin(b, Bin::Shl, tid, c2);
        let off0 = base;
        let lim0 = s.m.bin(b, Bin::Sub, cap, shift);
        let cl0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[off0, lim0]);
        let a0 = s.m.bin(b, Bin::Add, cl0, shift);
        let ld0 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h_srv, a0, undef, mask3, c4]);

        let off8 = s.m.bin(b, Bin::Add, base, c8);
        let cl8 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[off8, lim0]);
        let a8 = s.m.bin(b, Bin::Add, cl8, shift);
        let ld8 = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h_srv, a8, undef, mask3, c4]);

        let l0_0 = s.m.extract(b, ld0, 0);
        let l0_1 = s.m.extract(b, ld0, 1);
        let sum0 = s.m.bin(b, Bin::Add, l0_0, l0_1);
        let l8_0 = s.m.extract(b, ld8, 0);
        let l8_1 = s.m.extract(b, ld8, 1);
        let sum1 = s.m.bin(b, Bin::Add, l8_0, l8_1);

        // 2. Dead trailing load-lane narrowing (`mask=15` with only lane 0 and lane 1 live -> `mask=3`).
        let base16 = s.m.bin(b, Bin::Shl, tid, c4);
        let dead_ld = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            s.t.res_ret_i32,
            139,
            &[h_srv, base16, undef, mask15, c16],
        );
        let d0 = s.m.extract(b, dead_ld, 0);
        let d1 = s.m.extract(b, dead_ld, 1);

        // 3. `AlignedGranule16` OOO coalescing at `base16 + 16`: delta +24 and +16 out of order.
        let g_hi = s.m.bin(b, Bin::Add, base16, c24);
        let g_lo = s.m.bin(b, Bin::Add, base16, c16);
        let l_hi = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h_srv, g_hi, undef, mask3, c8]);
        let l_lo = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h_srv, g_lo, undef, mask3, c8]);
        let h0 = s.m.extract(b, l_hi, 0);
        let h1 = s.m.extract(b, l_hi, 1);
        let g_h = s.m.bin(b, Bin::Add, h0, h1);
        let lo0 = s.m.extract(b, l_lo, 0);
        let lo1 = s.m.extract(b, l_lo, 1);
        let g_l = s.m.bin(b, Bin::Add, lo0, lo1);
        let gsum = s.m.bin(b, Bin::Add, g_h, g_l);

        let sum01 = s.m.bin(b, Bin::Add, sum0, sum1);
        let d01 = s.m.bin(b, Bin::Add, d0, d1);
        let d_g = s.m.bin(b, Bin::Add, d01, gsum);
        let total = s.m.bin(b, Bin::Add, sum01, d_g);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, total, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);

        let srv_loads: Vec<(u8, u32)> = s
            .m
            .blocks
            .iter()
            .flat_map(|blk| blk.body.iter())
            .filter_map(|&id| match &s.m.insts[id as usize].op {
                Op::Call(f, args)
                    if s.m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32"
                        && args[1] == h_srv =>
                {
                    Some((test_int(&s.m, args[4])? as u8, test_int(&s.m, args[5])? as u32))
                }
                _ => None,
            })
            .collect();
        // Expect 3 loads on h_srv:
        //  - 3+3 coalesced over unaligned base + t253 shift -> (15, 4)
        //  - dead-lane narrowed mask=15 -> (3, 8) (align capped from 16 to 8!)
        //  - AlignedGranule16 OOO 3+3 -> (15, 16)
        assert_eq!(
            srv_loads,
            vec![(15, 4), (3, 8), (15, 16)],
            "expected t253 3+3->15, narrowed 15->3(align 8), and OOO granule 3+3->15: {srv_loads:?}"
        );
    }

    #[test]
    fn track9b2_simplify_pack_unpack_f16_shifts_and_align_folding() {
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let h_srv = s.root_srv_handle(0);
        let h_uav = s.root_uav_handle(0);
        let (c0, c1, c2, c3, c4, c8, c16, ffff) = (
            s.m.i32(0), s.m.i32(1), s.m.i32(2), s.m.i32(3), s.m.i32(4), s.m.i32(8), s.m.i32(16), s.m.i32(0xffff),
        );
        let (undef, mask1, mask3) = (s.m.undef(s.t.i32), s.m.i8(1), s.m.i8(3));
        let i16t = s.m.int(16);
        let f16t = s.m.half();

        let ld = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h_srv, c0, undef, mask3, c8]);
        let x = s.m.extract(b, ld, 0);
        let y = s.m.extract(b, ld, 1);

        // 1. Pack/unpack peepholes.
        let lo = s.m.bin(b, Bin::And, x, ffff);
        let hi = s.m.bin(b, Bin::And, y, ffff);
        let hi_sh = s.m.bin(b, Bin::Shl, hi, c16);
        let packed = s.m.bin(b, Bin::Or, hi_sh, lo);
        let un_lo = s.m.bin(b, Bin::And, packed, ffff);
        let un_hi = s.m.bin(b, Bin::LShr, packed, c16);

        // 2. Native half pack/unpack + legacyF16ToF32 -> FpExt + FpTrunc(FpExt(h)) -> h.
        let x16 = s.m.cast(b, Cast::Trunc, x, i16t);
        let h0 = s.m.cast(b, Cast::Bitcast, x16, f16t);
        let h_alu = s.m.bin(b, Bin::Add, h0, h0);
        let h0_i16 = s.m.cast(b, Cast::Bitcast, h_alu, i16t);
        let h_bits = s.m.cast(b, Cast::ZExt, h0_i16, s.t.i32);
        let leg_f32 = s.op(b, "legacyF16ToF32", Attr::ReadNone, s.t.f32, 131, &[h_bits]);
        let rt_h = s.m.cast(b, Cast::FpTrunc, leg_f32, f16t);
        let rt_i16 = s.m.cast(b, Cast::Bitcast, rt_h, i16t);
        let rt_i = s.m.cast(b, Cast::ZExt, rt_i16, s.t.i32);

        // 3. Shift-chain + ashr(shl(small, 16), 16) + known_align And/Cmp folding.
        let sh2 = s.m.bin(b, Bin::Shl, x, c2);
        let sh_chain = s.m.bin(b, Bin::Shl, sh2, c3);
        let align_and = s.m.bin(b, Bin::And, sh_chain, c3); // must fold to 0!
        let align_cmp = s.m.cmp(b, pred::EQ, sh_chain, c1); // must fold to false!
        let align_sel = s.m.select(b, align_cmp, y, align_and);
        let k7fff = s.m.i32(0x7fff);
        let small = s.m.bin(b, Bin::And, y, k7fff);
        let small_sh = s.m.bin(b, Bin::Shl, small, c16);
        let sext_noop = s.m.bin(b, Bin::AShr, small_sh, c16); // must fold to small!

        // 4. FAbs / Saturate idempotence.
        let xf = s.m.cast(b, Cast::Bitcast, x, s.t.f32);
        let a1 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[xf]);
        let a2 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[a1]);
        let s1 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[a2]);
        let s2 = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[s1]);
        let s2i = s.m.cast(b, Cast::Bitcast, s2, s.t.i32);

        let out0 = s.m.bin(b, Bin::Xor, un_lo, un_hi);
        let out1 = s.m.bin(b, Bin::Xor, rt_i, align_sel);
        let out2 = s.m.bin(b, Bin::Xor, sext_noop, s2i);
        let out01 = s.m.bin(b, Bin::Xor, out0, out1);
        let out = s.m.bin(b, Bin::Xor, out01, out2);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h_uav, c0, undef, out, undef, undef, undef, mask1, c4],
        );
        s.m.terminate(b, Term::Ret);

        s.m.optimise(ALL);

        // Verify `legacyF16ToF32` was eliminated completely, `AShr` was eliminated,
        // `Or` (packed) was eliminated, and only 1 FAbs + 1 Saturate remain.
        let mut legacy = 0;
        let mut ashr = 0;
        let mut or_ops = 0;
        let mut fabs = 0;
        let mut sat = 0;
        for blk in &s.m.blocks {
            for &id in &blk.body {
                match &s.m.insts[id as usize].op {
                    Op::Bin(Bin::AShr, _, _) => ashr += 1,
                    Op::Bin(Bin::Or, _, _) => or_ops += 1,
                    Op::Call(f, args) => {
                        let name = s.m.funcs[*f as usize].name.as_str();
                        if name == "dx.op.legacyF16ToF32" {
                            legacy += 1;
                        } else if name == "dx.op.unary.f32" {
                            match test_int(&s.m, args[0]) {
                                Some(6) => fabs += 1,
                                Some(7) => sat += 1,
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(legacy, 0, "legacyF16ToF32(zext(bitcast(half))) must fold to FpExt and cancel FpTrunc");
        assert_eq!(ashr, 0, "ashr(shl(small, 16), 16) must fold to small");
        assert_eq!(or_ops, 0, "packed hi|lo must cancel in both low-mask and high-shift unpack");
        assert_eq!(fabs, 1, "FAbs(FAbs(x)) must collapse to 1 FAbs");
        assert_eq!(sat, 1, "Saturate(Saturate(x)) must collapse to 1 Saturate");
    }

    #[test]
    fn track9c2_factor_select_patterns_3_4_5_and_nested() {
        let mut k = kit();
        let (p0, p1, p2, p3, p4) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3), k.m.i32(4));
        let m0 = k.m.call(k.b, k.reads, vec![p0, p0]);
        let m1 = k.m.call(k.b, k.reads, vec![p0, p1]);
        let m2 = k.m.call(k.b, k.reads, vec![p0, p2]);
        let m3 = k.m.call(k.b, k.reads, vec![p0, p3]);
        let m4 = k.m.call(k.b, k.reads, vec![p0, p4]);
        let a = k.m.cmp(k.b, pred::NE, m0, p0);
        let b = k.m.cmp(k.b, pred::NE, m1, p0);
        let c = k.m.cmp(k.b, pred::NE, m2, p0);
        let d = k.m.cmp(k.b, pred::NE, m3, p0);
        let e = k.m.cmp(k.b, pred::NE, m4, p0);

        // Pattern 3: `select(c, and(a, b), a)` -> `and(a, or(!c, b))`.
        let p3_and = k.m.bin(k.b, Bin::And, a, b);
        let p3_sel = k.m.select(k.b, c, p3_and, a);

        // Pattern 4: `select(c, a, or(a, d))` -> `or(a, and(!c, d))`.
        let p4_or = k.m.bin(k.b, Bin::Or, a, d);
        let p4_sel = k.m.select(k.b, c, a, p4_or);

        // Pattern 5 (both single-use, swapped operand order):
        // `select(c, and(b, a), and(a, d))` -> `and(a, select(c, b, d))`.
        let p5_l = k.m.bin(k.b, Bin::And, b, a);
        let p5_r = k.m.bin(k.b, Bin::And, a, d);
        let p5_sel = k.m.select(k.b, c, p5_l, p5_r);

        // Pattern 5 NEGATIVE: both arms multi-use -> MUST NOT rewrite!
        let p5_ml = k.m.bin(k.b, Bin::Or, a, b);
        let p5_mr = k.m.bin(k.b, Bin::Or, d, a);
        let p5_msel = k.m.select(k.b, c, p5_ml, p5_mr);

        // Nested single-use select collapse:
        // `select(d, select(c, a, b), b)` -> `select(and(d, c), a, b)`.
        let n_in = k.m.select(k.b, c, a, b);
        let n_out = k.m.select(k.b, d, n_in, b);

        for (v, tag) in [
            (p3_sel, p0),
            (p4_sel, p1),
            (p5_sel, p2),
            (p5_ml, p3),
            (p5_mr, p4),
            (p5_msel, p0),
            (n_out, p1),
            (e, p2),
        ] {
            let w = k.m.select(k.b, v, p1, p0);
            k.m.call(k.b, k.writes, vec![w, tag]);
        }
        k.m.terminate(k.b, Term::Ret);

        fn op_of(m: &Module, v: V) -> &Op {
            let V::Inst(id) = v else { panic!("expected inst") };
            &m.insts[id as usize].op
        }

        assert!(k.m.factor_select_i1());
        assert!(
            matches!(op_of(&k.m, p3_sel), Op::Bin(Bin::And, x, _) if *x == a),
            "Pattern 3 must factor `a` into outer And"
        );
        assert!(
            matches!(op_of(&k.m, p4_sel), Op::Bin(Bin::Or, x, _) if *x == a),
            "Pattern 4 must factor `a` into outer Or"
        );
        assert!(
            matches!(op_of(&k.m, p5_sel), Op::Bin(Bin::And, x, _) if *x == a),
            "Pattern 5 must factor common operand `a` across swapped And arms"
        );
        assert!(
            matches!(op_of(&k.m, p5_msel), Op::Select(cc, tt, ff) if *cc == c && *tt == p5_ml && *ff == p5_mr),
            "Pattern 5 MUST NOT rewrite when both arms are multi-use"
        );
        assert!(
            matches!(op_of(&k.m, n_in), Op::Bin(Bin::And, x, y) if *x == d && *y == c),
            "nested single-use select must collapse into And(d, c)"
        );
        assert!(
            matches!(op_of(&k.m, n_out), Op::Select(cc, tt, ff) if *cc == n_in && *tt == a && *ff == b),
            "outer nested select must test collapsed And(d, c)"
        );
        k.m.write();
    }

    #[test]
    fn guarded_demand_unwraps_chains_conjunctions_and_bitcast_selects() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let old1 = m.call(b, reads, vec![z, k4]);
        let old2 = m.call(b, reads, vec![z, k5]);
        let x1 = m.call(b, reads, vec![z, k6]);
        let x2 = m.call(b, reads, vec![z, k7]);

        let c0 = m.cmp(b, pred::NE, r0, z);
        let c1 = m.cmp(b, pred::NE, r1, z);
        let c2 = m.cmp(b, pred::NE, r2, z);
        let vcc = m.cmp(b, pred::IUGT, x1, x2);
        let g1 = m.bin(b, Bin::And, c0, c1);
        let g2_tail = m.bin(b, Bin::And, c1, c2);
        let g2 = m.bin(b, Bin::And, c0, g2_tail);

        let f1 = m.cast(b, Cast::Bitcast, x1, f32t);
        let f2 = m.cast(b, Cast::Bitcast, x2, f32t);
        let f1_i = m.cast(b, Cast::Bitcast, f1, i32t);
        let s1 = m.select(b, g1, f1_i, old1);

        let s1_f = m.cast(b, Cast::Bitcast, s1, f32t);
        let sum = m.bin(b, Bin::Add, s1_f, f2);
        let sum_i = m.cast(b, Cast::Bitcast, sum, i32t);
        let prod = m.bin(b, Bin::Mul, sum, f2);
        let prod_i = m.cast(b, Cast::Bitcast, prod, i32t);
        let out_branch = m.select(b, vcc, prod_i, sum_i);
        let out = m.select(b, g2, out_branch, old2);

        m.call(b, writes, vec![out, z]);
        m.terminate(b, Term::Ret);

        m.optimise(GUARDED | FOLD | REUSE | DEAD);
        let selects: Vec<_> = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .copied()
            .collect();
        assert_eq!(selects.len(), 2, "expected 2 selects, got {}", selects.len());
        m.write();
    }

    #[test]
    fn guard_facts_keep_true_arm_guard_after_false_arm_use() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (z, k1, k2, k3, k4, k5, k6, k7) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(5),
            m.i32(6),
            m.i32(7),
        );
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let a = m.call(b, reads, vec![z, k3]);
        let oa = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let y = m.call(b, reads, vec![z, k6]);
        let g0 = m.cmp(b, pred::NE, r0, z);
        let g1 = m.cmp(b, pred::NE, r1, z);
        let inner = m.select(b, g0, a, oa);
        let x = m.bin(b, Bin::Add, inner, k7);
        let s0 = m.select(b, g0, x, old);
        let s1 = m.select(b, g1, y, s0);
        m.call(b, writes, vec![s0, z]);
        m.call(b, writes, vec![s1, k1]);
        m.terminate(b, Term::Ret);
        m.optimise(GUARDED | FOLD | REUSE | DEAD);
        m.write();
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 2, "monotone demand must unwrap inner select, leaving 2");
        assert!(select_operands(&m, inner).is_some());
    }

    #[test]
    fn guarded_demand_negative_controls_preserve_traps_lanes_reads_derivatives_and_narrowed_false_arm() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let wave_sum = m.function("dx.op.waveActiveAllOp.i32", fty, Some(Attr::NoUnwind), false);
        let unary_fty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(unary_fty);
        let unary_f32 = m.function("dx.op.unary.f32", unary_fty, Some(Attr::ReadNone), false);

        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let d = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g1 = m.cmp(b, pred::NE, r0, z);
        let c2 = m.cmp(b, pred::NE, r1, z);
        let g2 = m.bin(b, Bin::And, g1, c2);

        // 1. Trapping integer UDiv: must NOT unwrap guarded divisor.
        let safe_div = m.select(b, g1, d, k1);
        let q = m.bin(b, Bin::UDiv, r1, safe_div);
        let out_div = m.select(b, g1, q, old);

        // 2. Cross-lane wave op: must NOT unwrap operand under `g1`.
        let lane_in = m.select(b, g1, d, z);
        let wsum = m.call(b, wave_sum, vec![k1, lane_in]);
        let out_wave = m.select(b, g1, wsum, old);

        // 3. Memory read (`Effect::Reads`): must NOT unwrap address/index under `g1`.
        let safe_idx = m.select(b, g1, d, k2);
        let loaded = m.call(b, reads, vec![safe_idx, k1]);
        let out_load = m.select(b, g1, loaded, old);

        // 4. False arm of narrowed guard `g2 = g1 & c2`: `g2 == false` does NOT
        //    imply `g1 == false`.
        let outer_g1 = m.select(b, g1, d, old);
        let out_narrow_f = m.select(b, g2, r1, outer_g1);

        // 5. Screen derivatives (`dx.op.unary.f32` opcodes 83..=86): read neighbor
        //    quad lanes and must NOT unwrap guarded operands, whereas pure per-lane
        //    `FAbs` (opcode 6) MUST unwrap.
        let zero_f = m.f32(0.0f32.to_bits());
        let d_f = m.cast(b, Cast::Bitcast, d, f32t);
        let mut deriv_sum = zero_f;
        let mut deriv_calls = Vec::new();
        for (idx, op_deriv) in [83u32, 84, 85, 86].into_iter().enumerate() {
            let op_k = m.i32(op_deriv);
            let old_slot = m.i32(10 + idx as u32);
            let old_read = m.call(b, reads, vec![z, old_slot]);
            let old_f = m.cast(b, Cast::Bitcast, old_read, f32t);
            let guarded_f = m.select(b, g1, d_f, old_f);
            let dv = m.call(b, unary_f32, vec![op_k, guarded_f]);
            deriv_calls.push(dv);
            deriv_sum = m.bin(b, Bin::Add, deriv_sum, dv);
        }
        let deriv_i = m.cast(b, Cast::Bitcast, deriv_sum, i32t);
        let out_deriv = m.select(b, g1, deriv_i, old);

        let fabs_k = m.i32(6);
        let k14 = m.i32(14);
        let fabs_old_i = m.call(b, reads, vec![z, k14]);
        let fabs_old = m.cast(b, Cast::Bitcast, fabs_old_i, f32t);
        let fabs_in = m.select(b, g1, d_f, fabs_old);
        let fabs_v = m.call(b, unary_f32, vec![fabs_k, fabs_in]);
        let fabs_i = m.cast(b, Cast::Bitcast, fabs_v, i32t);
        let out_fabs = m.select(b, g1, fabs_i, old);

        let s1 = m.bin(b, Bin::Add, out_div, out_wave);
        let s2 = m.bin(b, Bin::Add, out_load, out_narrow_f);
        let s3 = m.bin(b, Bin::Add, out_deriv, out_fabs);
        let s12 = m.bin(b, Bin::Add, s1, s2);
        let total = m.bin(b, Bin::Add, s12, s3);
        m.call(b, writes, vec![total, z]);
        m.terminate(b, Term::Ret);

        m.optimise(GUARDED | FOLD | REUSE | DEAD);
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(
            selects, 14,
            "8 baseline + 4 derivative-guarded selects + out_deriv + out_fabs (14) must remain while fabs_in unwraps"
        );
        for dv in deriv_calls {
            let V::Inst(call_id) = dv else { unreachable!() };
            let Op::Call(_, args) = &m.insts[call_id as usize].op else {
                panic!()
            };
            assert!(
                select_operands(&m, args[1]).is_some(),
                "derivative call {dv:?} must keep its guarded Select operand"
            );
        }
        let V::Inst(fabs_call_id) = fabs_v else { unreachable!() };
        let Op::Call(_, fabs_args) = &m.insts[fabs_call_id as usize].op else {
            panic!()
        };
        assert_eq!(fabs_args[1], d_f, "pure per-lane unary opcode 6 (FAbs) must unwrap to d_f");
        m.write();
    }

    #[test]
    fn guarded_demand_crossing_max_set_stays_sound_and_conservative() {
        for true_arm in [true, false] {
            let Kit {
                mut m,
                b,
                reads,
                writes,
            } = kit();
            let z = m.i32(0);
            let preds: Vec<V> = (1..=10)
                .map(|k| {
                    let kk = m.i32(k);
                    let r = m.call(b, reads, vec![z, kk]);
                    m.cmp(b, pred::NE, r, z)
                })
                .collect();
            let (k20, k21, k22, k23) = (m.i32(20), m.i32(21), m.i32(22), m.i32(23));
            let a_hi = m.call(b, reads, vec![z, k20]);
            let b_hi = m.call(b, reads, vec![z, k21]);
            let c_hi = m.call(b, reads, vec![z, k22]);
            let d_hi = m.call(b, reads, vec![z, k23]);
            let olds: Vec<V> = (30..40)
                .map(|k| {
                    let kk = m.i32(k);
                    m.call(b, reads, vec![z, kk])
                })
                .collect();

            // `preds[0]` fits within `MAX_SET = 8`; `preds[9]` overflows it and must
            // be conservatively dropped rather than folded unsoundly.
            let inner_kept = if true_arm {
                m.select(b, preds[0], a_hi, b_hi)
            } else {
                m.select(b, preds[0], b_hi, a_hi)
            };
            let inner_overflow = if true_arm {
                m.select(b, preds[9], c_hi, d_hi)
            } else {
                m.select(b, preds[9], d_hi, c_hi)
            };
            let leaf = m.bin(b, Bin::Add, inner_kept, inner_overflow);

            let mut cur = leaf;
            for i in (0..10).rev() {
                cur = if true_arm {
                    m.select(b, preds[i], cur, olds[i])
                } else {
                    m.select(b, preds[i], olds[i], cur)
                };
            }
            m.call(b, writes, vec![cur, z]);
            m.terminate(b, Term::Ret);

            m.optimise(GUARDED | FOLD | REUSE | DEAD);
            let selects: Vec<V> = m.blocks[b]
                .body
                .iter()
                .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();
            assert_eq!(
                selects.len(),
                11,
                "true_arm={true_arm}: 10 outer selects + saturated inner_overflow must remain"
            );
            assert!(
                !selects.contains(&inner_kept),
                "true_arm={true_arm}: predicate within MAX_SET=8 must still unwrap"
            );
            assert!(
                selects.contains(&inner_overflow),
                "true_arm={true_arm}: predicate past MAX_SET=8 must stay conservatively guarded"
            );
            let V::Inst(leaf_id) = leaf else { panic!("leaf must be inst") };
            assert!(
                matches!(
                    m.insts[leaf_id as usize].op,
                    Op::Bin(Bin::Add, x, y) if x == a_hi && y == inner_overflow
                ),
                "true_arm={true_arm}: unwrapped arm must keep a_hi and preserve inner_overflow"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_demand_multiblock_phi_overflow_stays_sound() {
        struct Probes {
            phi1: V,
            unwrapped: [V; 8],
            overflow_kept: [V; 8],
            required_kept: [V; 6],
            over_t8_else: V,
        }

        fn eval_module(m: &Module, slots: &FxHashMap<u32, u32>) -> Vec<(u32, u32)> {
            let mut vals = vec![0u32; m.insts.len()];
            let mut outputs = Vec::new();
            let val_of = |vals: &[u32], v: V| -> u32 {
                match v {
                    V::Const(c) => match m.consts[c as usize].1 {
                        Const::Int(k) => k as u32,
                        _ => panic!("unexpected non-int constant"),
                    },
                    V::Inst(i) => vals[i as usize],
                    _ => panic!("unexpected value kind"),
                }
            };
            let (mut prev, mut cur) = (usize::MAX, 0usize);
            for _ in 0..64 {
                let mut phi_updates = Vec::with_capacity(m.blocks[cur].phis.len());
                for &p in &m.blocks[cur].phis {
                    let Op::Phi(ref inc) = m.insts[p as usize].op else {
                        panic!("expected phi");
                    };
                    let &(v, _) = inc
                        .iter()
                        .find(|&&(_, from)| from == prev)
                        .expect("missing incoming phi edge");
                    phi_updates.push((p, val_of(&vals, v)));
                }
                for (p, v) in phi_updates {
                    vals[p as usize] = v;
                }
                for &i in &m.blocks[cur].body {
                    vals[i as usize] = match &m.insts[i as usize].op {
                        Op::Call(f, args) => match m.funcs[*f as usize].name.as_str() {
                            "dx.op.bufferLoad.i32" => {
                                let slot = val_of(&vals, args[1]);
                                slots.get(&slot).copied().unwrap_or(0)
                            }
                            "dx.op.bufferStore.i32" => {
                                outputs.push((val_of(&vals, args[0]), val_of(&vals, args[1])));
                                0
                            }
                            other => panic!("unexpected call {other}"),
                        },
                        Op::Cmp(p, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            match *p {
                                pred::EQ => u32::from(va == vb),
                                pred::NE => u32::from(va != vb),
                                _ => panic!("unexpected cmp {p}"),
                            }
                        }
                        Op::Bin(op, a, b) => {
                            let (va, vb) = (val_of(&vals, *a), val_of(&vals, *b));
                            let raw = match op {
                                Bin::Add => va.wrapping_add(vb),
                                Bin::Xor => va ^ vb,
                                Bin::And => va & vb,
                                Bin::Or => va | vb,
                                _ => panic!("unexpected bin {op:?}"),
                            };
                            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1))
                            {
                                raw & 1
                            } else {
                                raw
                            }
                        }
                        Op::Select(c, t, f) => {
                            if (val_of(&vals, *c) & 1) != 0 {
                                val_of(&vals, *t)
                            } else {
                                val_of(&vals, *f)
                            }
                        }
                        other => panic!("unexpected op {other:?}"),
                    };
                }
                match m.blocks[cur].term.expect("missing block terminator") {
                    Term::Ret => return outputs,
                    Term::Br(dst) => {
                        prev = cur;
                        cur = dst;
                    }
                    Term::CondBr(c, t, f) => {
                        let dst = if (val_of(&vals, c) & 1) != 0 { t } else { f };
                        prev = cur;
                        cur = dst;
                    }
                }
            }
            panic!("evaluation exceeded step bound");
        }

        let build = || -> (Module, Probes) {
            let Kit {
                mut m,
                b: entry,
                reads,
                writes,
            } = kit();
            let i32t = m.int(32);
            let z = m.i32(0);
            let k1 = m.i32(1);

            let load_slot = |m: &mut Module, blk: usize, slot: u32| -> V {
                let s = m.i32(slot);
                m.call(blk, reads, vec![z, s])
            };
            let load_pred = |m: &mut Module, blk: usize, slot: u32| -> V {
                let v = load_slot(m, blk, slot);
                m.cmp(blk, pred::NE, v, z)
            };

            let br0 = load_pred(&mut m, entry, 1);
            let br1 = load_pred(&mut m, entry, 2);
            let br2 = load_pred(&mut m, entry, 3);
            let t: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 10 + i)).collect();
            let f: Vec<V> = (0..11).map(|i| load_pred(&mut m, entry, 30 + i)).collect();
            let t_only_then = load_pred(&mut m, entry, 50);
            let t_only_else = load_pred(&mut m, entry, 51);
            let f_only_then = load_pred(&mut m, entry, 52);
            let f_only_else = load_pred(&mut m, entry, 53);
            let t_req = load_pred(&mut m, entry, 54);
            let f_req = load_pred(&mut m, entry, 55);

            let arms: Vec<(V, V)> = (0..22)
                .map(|i| {
                    let a = load_slot(&mut m, entry, 60 + 2 * i);
                    let b = load_slot(&mut m, entry, 61 + 2 * i);
                    (a, b)
                })
                .collect();
            let tag_b2_then = load_slot(&mut m, entry, 110);
            let tag_b2_else = load_slot(&mut m, entry, 111);
            let tag_b3_then = load_slot(&mut m, entry, 112);
            let tag_b3_else = load_slot(&mut m, entry, 113);
            let base_fb = load_slot(&mut m, entry, 114);
            let mut fb_seq = 0u32;
            let mut next_fb = |m: &mut Module| -> V {
                fb_seq += 1;
                let c = m.i32(fb_seq);
                m.bin(entry, Bin::Add, base_fb, c)
            };

            let b1_then = m.new_block();
            let b1_else = m.new_block();
            let join1 = m.new_block();
            let b2_then = m.new_block();
            let b2_else = m.new_block();
            let join2 = m.new_block();
            let b3_then = m.new_block();
            let b3_else = m.new_block();
            let exit = m.new_block();
            m.terminate(entry, Term::CondBr(br0, b1_then, b1_else));

            // Diamond 1 (`b1_then` / `b1_else` -> `join1`):
            // `t[0..=6]` and `f[0..=6]` fit within `MAX_SET = 8` on every path through
            // `phi3 -> phi2 -> phi1` and unwrap. `t[7..=10]` and `f[7..=10]` overflow
            // `MAX_SET = 8` (directly in `b3` or via DFS Visit-1 saturation before `phi2`
            // shrinks from 8 to 7) and stay conservatively guarded.
            let kept_t0_then = m.select(b1_then, t[0], arms[0].0, arms[0].1);
            let kept_t4_then = m.select(b1_then, t[4], arms[20].0, arms[20].1);
            let kept_f0_then = m.select(b1_then, f[0], arms[2].1, arms[2].0);
            let kept_f4_then = m.select(b1_then, f[4], arms[21].1, arms[21].0);
            let over_t7_then = m.select(b1_then, t[7], arms[4].0, arms[4].1);
            let over_t9_then = m.select(b1_then, t[9], arms[1].0, arms[1].1);
            let over_t10_then = m.select(b1_then, t[10], arms[5].0, arms[5].1);
            let over_f7_then = m.select(b1_then, f[7], arms[6].1, arms[6].0);
            let over_f9_then = m.select(b1_then, f[9], arms[3].1, arms[3].0);
            let over_f10_then = m.select(b1_then, f[10], arms[7].1, arms[7].0);
            let req_path_t = m.select(b1_then, t_only_then, arms[8].0, arms[8].1);
            let req_path_f = m.select(b1_then, f_only_then, arms[9].1, arms[9].0);
            let v1_then = [
                kept_t0_then,
                kept_t4_then,
                kept_f0_then,
                kept_f4_then,
                over_t7_then,
                over_t9_then,
                over_t10_then,
                over_f7_then,
                over_f9_then,
                over_f10_then,
                req_path_t,
                req_path_f,
            ]
            .into_iter()
            .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
            .unwrap();

            // `phi_shared` merges a saturated 8-guard consumer (`b3_then`) with a narrow
            // 3-guard consumer (`exit`), so `t[5]` / `f[5]` must stay guarded.
            let sh_kept_t0 = m.select(b1_then, t[0], arms[16].0, arms[16].1);
            let sh_kept_f0 = m.select(b1_then, f[0], arms[17].1, arms[17].0);
            let sh_req_t5 = m.select(b1_then, t[5], arms[18].0, arms[18].1);
            let sh_req_f5 = m.select(b1_then, f[5], arms[19].1, arms[19].0);
            let sh_then = [sh_kept_t0, sh_kept_f0, sh_req_t5, sh_req_f5]
                .into_iter()
                .reduce(|acc, x| m.bin(b1_then, Bin::Add, acc, x))
                .unwrap();
            m.terminate(b1_then, Term::Br(join1));

            // Direct select chain on `b1_else` incoming edge exercises PHI-operand rewriting.
            let req_unheld_t = m.select(b1_else, t_req, arms[10].0, arms[10].1);
            let req_unheld_f = m.select(b1_else, f_req, arms[11].1, arms[11].0);
            let core_else = m.bin(b1_else, Bin::Add, req_unheld_t, req_unheld_f);
            let over_f8_else = m.select(b1_else, f[8], arms[12].1, core_else);
            let over_t8_else = m.select(b1_else, t[8], over_f8_else, arms[13].1);
            let kept_f6_else = m.select(b1_else, f[6], arms[14].1, over_t8_else);
            let kept_t6_else = m.select(b1_else, t[6], kept_f6_else, arms[15].1);
            let sh_else = m.bin(b1_else, Bin::Xor, arms[0].0, arms[19].0);
            m.terminate(b1_else, Term::Br(join1));

            let phi1 = m.phi(join1, i32t);
            m.set_phi(phi1, vec![(v1_then, b1_then), (kept_t6_else, b1_else)]);
            let phi_shared = m.phi(join1, i32t);
            m.set_phi(phi_shared, vec![(sh_then, b1_then), (sh_else, b1_else)]);
            m.terminate(join1, Term::CondBr(br1, b2_then, b2_else));

            let mut wrap_guards =
                |m: &mut Module, blk: usize, inner: V, t_gs: &[V], f_gs: &[V]| -> V {
                    let mut cur = inner;
                    for &fg in f_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, fg, fb, cur);
                    }
                    for &tg in t_gs.iter().rev() {
                        let fb = next_fb(m);
                        cur = m.select(blk, tg, cur, fb);
                    }
                    cur
                };

            // Diamond 2 (`b2_then` / `b2_else` -> `join2`): refills slot 8 with `t[9]` / `f[9]`
            // and overflows again on `t[10]` / `f[10]`.
            let s2_then_in = m.bin(b2_then, Bin::Add, phi1, tag_b2_then);
            let s2_then = wrap_guards(&mut m, b2_then, s2_then_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_then, Term::Br(join2));

            let s2_else_in = m.bin(b2_else, Bin::Xor, phi1, tag_b2_else);
            let s2_else = wrap_guards(&mut m, b2_else, s2_else_in, &[t[9], t[10]], &[f[9], f[10]]);
            m.terminate(b2_else, Term::Br(join2));

            let phi2 = m.phi(join2, i32t);
            m.set_phi(phi2, vec![(s2_then, b2_then), (s2_else, b2_else)]);
            m.terminate(join2, Term::CondBr(br2, b3_then, b3_else));

            // Diamond 3 (`b3_then` / `b3_else` -> `exit`): each arm saturates `MAX_SET = 8`
            // with 4 exit guards + 4 arm guards, dropping `t[7..=8]` and `f[7..=8]`, before
            // `phi2` intersects away `t_only_*` / `f_only_*` down to 7 shared guards.
            let b3_then_sum = m.bin(b3_then, Bin::Add, phi2, phi_shared);
            let b3_then_in = m.bin(b3_then, Bin::Add, b3_then_sum, tag_b3_then);
            let s3_then = wrap_guards(
                &mut m,
                b3_then,
                b3_then_in,
                &[t[4], t[5], t[6], t_only_then, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_then, f[7], f[8]],
            );
            m.terminate(b3_then, Term::Br(exit));

            let b3_else_in = m.bin(b3_else, Bin::Xor, phi2, tag_b3_else);
            let s3_else = wrap_guards(
                &mut m,
                b3_else,
                b3_else_in,
                &[t[4], t[5], t[6], t_only_else, t[7], t[8]],
                &[f[4], f[5], f[6], f_only_else, f[7], f[8]],
            );
            m.terminate(b3_else, Term::Br(exit));

            let phi3 = m.phi(exit, i32t);
            m.set_phi(phi3, vec![(s3_then, b3_then), (s3_else, b3_else)]);
            let out_main = wrap_guards(&mut m, exit, phi3, &t[0..4], &f[0..4]);
            m.call(exit, writes, vec![out_main, z]);

            let narrow_hop = m.bin(exit, Bin::Add, phi_shared, tag_b2_then);
            let out_narrow = wrap_guards(&mut m, exit, narrow_hop, &t[0..3], &f[0..3]);
            m.call(exit, writes, vec![out_narrow, k1]);
            m.terminate(exit, Term::Ret);

            let probes = Probes {
                phi1,
                unwrapped: [
                    kept_t0_then,
                    kept_t4_then,
                    kept_f0_then,
                    kept_f4_then,
                    kept_t6_else,
                    kept_f6_else,
                    sh_kept_t0,
                    sh_kept_f0,
                ],
                overflow_kept: [
                    over_t7_then,
                    over_t9_then,
                    over_t10_then,
                    over_f7_then,
                    over_f9_then,
                    over_f10_then,
                    over_t8_else,
                    over_f8_else,
                ],
                required_kept: [
                    req_path_t,
                    req_path_f,
                    req_unheld_t,
                    req_unheld_f,
                    sh_req_t5,
                    sh_req_f5,
                ],
                over_t8_else,
            };
            (m, probes)
        };

        let (m_ref, _) = build();
        m_ref.write();

        for passes in [GUARDED | FOLD | REUSE | DEAD, ALL] {
            let (mut m_opt, probes) = build();
            m_opt.optimise(passes);
            m_opt.write();

            assert_eq!(
                m_opt.reached().iter().filter(|&&r| r).count(),
                10,
                "passes={passes}: all 10 multi-diamond blocks must remain reachable"
            );
            let live_selects: Vec<V> = m_opt
                .blocks
                .iter()
                .flat_map(|blk| &blk.body)
                .filter(|&&i| matches!(m_opt.insts[i as usize].op, Op::Select(..)))
                .map(|&i| V::Inst(i))
                .collect();

            for v in probes.unwrapped {
                assert!(
                    !live_selects.contains(&v),
                    "passes={passes}: within-cap select {v:?} must unwrap across PHIs"
                );
            }
            for v in probes.overflow_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: overflow select {v:?} past MAX_SET=8 must stay guarded"
                );
            }
            for v in probes.required_kept {
                assert!(
                    live_selects.contains(&v),
                    "passes={passes}: semantically required select {v:?} must never be removed"
                );
            }
            let V::Inst(phi1_id) = probes.phi1 else {
                panic!("phi1 must be inst");
            };
            let Op::Phi(ref phi1_inc) = m_opt.insts[phi1_id as usize].op else {
                panic!("phi1 must remain a phi");
            };
            assert!(
                phi1_inc.iter().any(|&(v, _)| v == probes.over_t8_else),
                "passes={passes}: phi1 else-edge must unwrap within-cap guards and stop at overflow select"
            );

            let base_env = |br_mask: u32| -> FxHashMap<u32, u32> {
                let mut env = FxHashMap::default();
                for bit in 0..3u32 {
                    env.insert(1 + bit, (br_mask >> bit) & 1);
                }
                for i in 0..11u32 {
                    env.insert(10 + i, 1);
                    env.insert(30 + i, 0);
                }
                env.insert(50, 1);
                env.insert(51, 1);
                env.insert(52, 0);
                env.insert(53, 0);
                env.insert(54, 1);
                env.insert(55, 0);
                for slot in 60..=114u32 {
                    env.insert(slot, slot.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A);
                }
                env
            };

            // Verify every required select is observable and preserved across flips.
            for (br_mask, slot, flipped, out_idx) in [
                (0b011u32, 50u32, 0u32, 0usize),
                (0b011, 52, 1, 0),
                (0b010, 54, 0, 0),
                (0b010, 55, 1, 0),
                (0b111, 15, 0, 1),
                (0b111, 35, 1, 1),
            ] {
                let env_base = base_env(br_mask);
                let mut env_flip = env_base.clone();
                env_flip.insert(slot, flipped);
                let ref_base = eval_module(&m_ref, &env_base);
                let ref_flip = eval_module(&m_ref, &env_flip);
                assert_ne!(
                    ref_base[out_idx], ref_flip[out_idx],
                    "slot {slot} must be semantically observable in output {out_idx}"
                );
                assert_eq!(eval_module(&m_opt, &env_base), ref_base);
                assert_eq!(eval_module(&m_opt, &env_flip), ref_flip);
            }

            // All 8 CFG branch paths and single-predicate perturbations across all 28 predicates.
            let all_pred_slots: Vec<u32> = (10..21).chain(30..41).chain(50..=55).collect();
            for br_mask in 0..8u32 {
                let env = base_env(br_mask);
                assert_eq!(eval_module(&m_opt, &env), eval_module(&m_ref, &env));
                for &slot in &all_pred_slots {
                    let mut tweaked = env.clone();
                    tweaked.insert(slot, tweaked[&slot] ^ 1);
                    assert_eq!(
                        eval_module(&m_opt, &tweaked),
                        eval_module(&m_ref, &tweaked),
                        "passes={passes}, br_mask={br_mask:#b}, flipped slot={slot}"
                    );
                }
            }

            // Pseudo-random truth assignments mixing true/false guards and branch paths.
            let mut rng = 0xD1B5_4A32_D192_ED03u64;
            for seed in 0..256u32 {
                let mut env = FxHashMap::default();
                for slot in (1..=3).chain(10..21).chain(30..41).chain(50..=55) {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    env.insert(slot, (rng & 1) as u32);
                }
                for slot in 60..=114u32 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    env.insert(slot, (rng >> 32) as u32 ^ seed);
                }
                assert_eq!(
                    eval_module(&m_opt, &env),
                    eval_module(&m_ref, &env),
                    "passes={passes}: mismatch on random assignment {seed}"
                );
            }
        }
    }

    #[test]
    fn guarded_demand_same_block_header_cond_not_used_on_backedge() {
        for use_header_phi in [false, true] {
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let init_v = m.call(b, reads, vec![z, k1]);
            let a = m.call(b, reads, vec![z, k2]);
            let b_val = m.call(b, reads, vec![z, k3]);
            let init_c = m.cmp(b, pred::NE, init_v, z);

            let head = m.new_block();
            let latch = m.new_block();
            let exit = m.new_block();
            m.terminate(b, Term::Br(head));

            let p = m.phi(head, i32t);
            let step = m.call(head, reads, vec![k1, z]);
            let cmp_c = m.cmp(head, pred::NE, step, z);
            let (c, c_phi) = if use_header_phi {
                let cp = m.phi(head, i1t);
                (cp, Some(cp))
            } else {
                (cmp_c, None)
            };
            m.terminate(head, Term::CondBr(c, latch, exit));

            // Back-edge value guarded by `c` defined in `head` (same block as `p`!):
            // on the back edge `c` comes from the previous iteration relative to `p`'s entry.
            let v = m.select(latch, c, a, b_val);
            let next_c = m.cmp(latch, pred::NE, a, z);
            m.terminate(latch, Term::Br(head));
            m.set_phi(p, vec![(init_v, b), (v, latch)]);
            if let Some(cp) = c_phi {
                m.set_phi(cp, vec![(init_c, b), (next_c, latch)]);
            }

            let out = m.select(exit, c, p, k3);
            m.call(exit, writes, vec![out, z]);
            m.terminate(exit, Term::Ret);

            m.optimise(GUARDED | FOLD | DEAD);
            let Op::Phi(inc) = &m.insts[match p {
                V::Inst(id) => id as usize,
                _ => unreachable!(),
            }]
            .op
            else {
                panic!()
            };
            assert!(
                inc.iter().any(|&(val, from)| from == latch && val == v),
                "use_header_phi={use_header_phi}: same-block header condition must not unwrap back-edge select v"
            );
            assert!(select_operands(&m, v).is_some());
            m.write();
        }
    }

    #[test]
    fn guarded_demand_and_does_not_unwrap_into_poison_cone() {
        for use_shift in [false, true] {
            let Kit { mut m, b, reads, writes } = kit();
            let (i32t, f32t) = (m.int(32), m.float());
            let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let g = m.cmp(b, pred::NE, r0, z);

            let rhs = if use_shift {
                let inner = m.select(b, g, r1, z);
                let shifted = m.bin(b, Bin::Shl, k1, inner);
                m.cmp(b, pred::NE, shifted, z)
            } else {
                let xf = m.cast(b, Cast::Bitcast, r1, f32t);
                let zf = m.f32(0.0f32.to_bits());
                let inner = m.select(b, g, xf, zf);
                let conv = m.cast(b, Cast::FpToSi, inner, i32t);
                m.cmp(b, pred::NE, conv, z)
            };
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(GUARDED | FOLD | DEAD);
            let has_select = m.blocks[b]
                .body
                .iter()
                .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..)));
            assert!(
                has_select,
                "use_shift={use_shift}: and(g, rhs) must keep inner select guarding poison-capable op"
            );
            m.write();
        }

        // Direct `and(g, select(g, icmp(fptosi(x), 0), fallback))`: must keep select
        // (uses a dynamic fallback arm so upstream `select(c, t, false) -> and(c, t)`
        // does not rewrite it before `guarded_demand` runs).
        let Kit { mut m, b, reads, writes } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let r2 = m.call(b, reads, vec![z, k3]);
        let g = m.cmp(b, pred::NE, r0, z);
        let xf = m.cast(b, Cast::Bitcast, r1, f32t);
        let conv = m.cast(b, Cast::FpToSi, xf, i32t);
        let cmp = m.cmp(b, pred::NE, conv, z);
        let fallback = m.cmp(b, pred::NE, r2, z);
        let inner = m.select(b, g, cmp, fallback);
        let cond = m.bin(b, Bin::And, g, inner);
        let (t_blk, f_blk) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
        m.call(t_blk, writes, vec![k1, z]);
        m.terminate(t_blk, Term::Ret);
        m.call(f_blk, writes, vec![z, z]);
        m.terminate(f_blk, Term::Ret);

        m.optimise(GUARDED | FOLD | DEAD);
        assert!(
            m.blocks[b].body.iter().any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
            "direct and(g, select(g, icmp(fptosi(x), 0), fallback)) must keep select"
        );
        m.write();
    }

    #[test]
    fn guarded_demand_xor_true_and_or_false_arms() {
        let Kit { mut m, b, reads, writes } = kit();
        let z = m.i32(0);
        let (k1, k2, k3, k4, k5) = (m.i32(1), m.i32(2), m.i32(3), m.i32(4), m.i32(5));
        let ra = m.call(b, reads, vec![z, k1]);
        let rb = m.call(b, reads, vec![z, k2]);
        let va = m.call(b, reads, vec![z, k3]);
        let vb = m.call(b, reads, vec![z, k4]);
        let old = m.call(b, reads, vec![z, k5]);
        let g = m.cmp(b, pred::NE, ra, z);
        let h = m.cmp(b, pred::NE, rb, z);

        // 1. `select(g, select(xor(g, true), a, b), old)` -> outer takes `g == true` => `xor(g, true) == false` => `b`.
        let bt = m.bool(true);
        let neg_g = m.bin(b, Bin::Xor, g, bt);
        let inner1 = m.select(b, neg_g, va, vb);
        let s1 = m.select(b, g, inner1, old);

        // 2. `select(or(g, h), old, select(g, va, vb))` -> false arm knows `g == false` & `h == false` => `vb`.
        let or_gh = m.bin(b, Bin::Or, g, h);
        let inner2 = m.select(b, g, va, vb);
        let s2 = m.select(b, or_gh, old, inner2);

        let sum = m.bin(b, Bin::Add, s1, s2);
        m.call(b, writes, vec![sum, z]);
        m.terminate(b, Term::Ret);

        m.optimise(GUARDED | FOLD | DEAD);
        assert_eq!(select_operands(&m, s1), Some((g, vb, old)));
        assert_eq!(select_operands(&m, s2), Some((or_gh, old, vb)));
        m.write();
    }

    #[test]
    fn speculatable_name_table() {
        let mut m = Module::default();
        let x = m.i32(42);
        for (name, opcode, want) in [
            ("unary.f32", Some(6u32), true),
            ("unary.f32", Some(29), true),
            ("unary.f32", Some(5), false),
            ("unary.f32", Some(31), false),
            ("unary.f32", Some(83), false),
            ("unary.f32", Some(84), false),
            ("unary.f32", Some(85), false),
            ("unary.f32", Some(86), false),
            ("binary.f32", Some(35), true),
            ("binary.f32", Some(36), true),
            ("binary.i32", Some(37), true),
            ("binary.i32", Some(38), true),
            ("binary.i32", Some(39), true),
            ("binary.i32", Some(40), true),
            ("binary.i32", Some(34), false),
            ("binary.i32", Some(41), false),
            ("binary.i32", Some(0), false),
            ("unaryBits.i32", Some(0), true),
            ("tertiary.i32", Some(0), true),
            ("dot4.f32", None, true),
            ("binaryWithTwoOuts.i32", None, false),
            ("createHandle", None, false),
            ("loadInput.f32", None, false),
            ("cbufferLoadLegacy.i32", None, false),
        ] {
            let args = match opcode {
                Some(op) => vec![m.i32(op), x],
                None => vec![x],
            };
            assert_eq!(
                m.is_speculatable_pure_call(name, &args),
                want,
                "{name} opcode={opcode:?}"
            );
        }
        // Non-constant or missing opcodes on `unary` and `binary` must be rejected.
        let b = m.new_block();
        let one = m.i32(1);
        let dyn_op = m.bin(b, Bin::Add, x, one);
        assert!(!m.is_speculatable_pure_call("unary.f32", &[dyn_op, x]));
        assert!(!m.is_speculatable_pure_call("unary.f32", &[]));
        assert!(!m.is_speculatable_pure_call("binary.i32", &[dyn_op, x, x]));
        assert!(!m.is_speculatable_pure_call("binary.i32", &[]));
    }

    #[test]
    fn guarded_demand_binary_opcode_whitelist_and_zero_divisor() {
        // (a) Non-whitelisted and non-constant `dx.op.binary.*` opcodes must NOT
        //     propagate left-hand `and` facts across them.
        for dynamic_opcode in [false, true] {
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let bin_fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_fty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_fty, Some(Attr::ReadNone), false);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let r2 = m.call(b, reads, vec![z, k3]);
            let g = m.cmp(b, pred::NE, r0, z);
            let inner = m.select(b, g, r1, k1);
            let op_arg = if dynamic_opcode { r2 } else { m.i32(41) };
            let res = m.call(b, bin_i32, vec![op_arg, r2, inner]);
            let rhs = m.cmp(b, pred::NE, res, z);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(GUARDED | FOLD | DEAD);
            assert!(
                m.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
                "dynamic_opcode={dynamic_opcode}: non-whitelisted dx.op.binary must keep guarded select"
            );
            m.write();
        }

        // (b1) Whitelisted `dx.op.binary.*` (`IMin` = 38 and `FMax` = 35) remain
        //      speculatable and unwrap inner guarded selects under `and(g, rhs)`.
        {
            let Kit { mut m, b, reads, writes } = kit();
            let i32t = m.int(32);
            let bin_fty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            m.ptr(bin_fty);
            let bin_i32 = m.function("dx.op.binary.i32", bin_fty, Some(Attr::ReadNone), false);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let r2 = m.call(b, reads, vec![z, k3]);
            let g = m.cmp(b, pred::NE, r0, z);
            let inner = m.select(b, g, r1, k1);
            let imin = m.i32(38);
            let res = m.call(b, bin_i32, vec![imin, r2, inner]);
            let rhs = m.cmp(b, pred::NE, res, z);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(GUARDED | FOLD | DEAD);
            assert!(
                !m.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
                "whitelisted dx.op.binary IMin (38) must unwrap guarded select under and"
            );
            let V::Inst(res_id) = res else { unreachable!() };
            assert!(matches!(
                &m.insts[res_id as usize].op,
                Op::Call(_, args) if args.as_slice() == [imin, r2, r1]
            ));
            m.write();
        }
        {
            let Kit { mut m, b, reads, writes } = kit();
            let (i32t, f32t) = (m.int(32), m.float());
            let bin_fty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
            m.ptr(bin_fty);
            let bin_f32 = m.function("dx.op.binary.f32", bin_fty, Some(Attr::ReadNone), false);
            let (z, k1, k2, k3) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3));
            let r0 = m.call(b, reads, vec![z, k1]);
            let r1 = m.call(b, reads, vec![z, k2]);
            let r2 = m.call(b, reads, vec![z, k3]);
            let r1_f = m.cast(b, Cast::Bitcast, r1, f32t);
            let r2_f = m.cast(b, Cast::Bitcast, r2, f32t);
            let zf = m.f32(0.0f32.to_bits());
            let one_f = m.f32(1.0f32.to_bits());
            let g = m.cmp(b, pred::NE, r0, z);
            let inner = m.select(b, g, r1_f, one_f);
            let fmax = m.i32(35);
            let res = m.call(b, bin_f32, vec![fmax, r2_f, inner]);
            let rhs = m.cmp(b, pred::ONE, res, zf);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(GUARDED | FOLD | DEAD);
            assert!(
                !m.blocks[b]
                    .body
                    .iter()
                    .any(|&i| matches!(m.insts[i as usize].op, Op::Select(..))),
                "whitelisted dx.op.binary FMax (35) must unwrap guarded select under and"
            );
            let V::Inst(res_id) = res else { unreachable!() };
            assert!(matches!(
                &m.insts[res_id as usize].op,
                Op::Call(_, args) if args.as_slice() == [fmax, r2_f, r1_f]
            ));
            m.write();
        }

        // (b2) Guarded integer div/rem with a potential zero divisor (`sdiv` / `urem`)
        //      under `and(denom != 0, icmp(op(num, select(denom != 0, denom, 1)), 0))`
        //      must NOT speculate/unwrap the divisor guard.
        for op in [Bin::SDiv, Bin::URem] {
            let Kit { mut m, b, reads, writes } = kit();
            let (z, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
            let denom = m.call(b, reads, vec![z, k1]);
            let num = m.call(b, reads, vec![z, k2]);
            let g = m.cmp(b, pred::NE, denom, z);
            let safe_denom = m.select(b, g, denom, k1);
            let q = m.bin(b, op, num, safe_denom);
            let rhs = m.cmp(b, pred::NE, q, z);
            let cond = m.bin(b, Bin::And, g, rhs);
            let (t_blk, f_blk) = (m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(cond, t_blk, f_blk));
            m.call(t_blk, writes, vec![k1, z]);
            m.terminate(t_blk, Term::Ret);
            m.call(f_blk, writes, vec![z, z]);
            m.terminate(f_blk, Term::Ret);

            m.optimise(GUARDED | FOLD | DEAD);
            assert!(
                select_operands(&m, safe_denom).is_some(),
                "{op:?}: and(denom != 0, rhs) must keep guarded non-zero divisor select"
            );
            m.write();
        }
    }

    #[test]
    fn guarded_demand_sdiv_urem_divisor_kept_and_fdiv_unwrapped() {
        let Kit { mut m, b, reads, writes } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (z, k1, k2, k3, k4) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(4));
        let cond_v = m.call(b, reads, vec![z, k1]);
        let num = m.call(b, reads, vec![z, k2]);
        let denom = m.call(b, reads, vec![z, k3]);
        let old = m.call(b, reads, vec![z, k4]);
        let g = m.cmp(b, pred::NE, cond_v, z);

        // Integer SDiv and URem must keep their guarded nonzero divisor.
        let safe_sdiv = m.select(b, g, denom, k1);
        let q_s = m.bin(b, Bin::SDiv, num, safe_sdiv);
        let out_s = m.select(b, g, q_s, old);

        let safe_urem = m.select(b, g, denom, k2);
        let q_u = m.bin(b, Bin::URem, num, safe_urem);
        let out_u = m.select(b, g, q_u, old);

        // Float division (`Op::Bin(Bin::SDiv, ..)` on `TypeDef::Float`) never traps and unwraps.
        let num_f = m.cast(b, Cast::Bitcast, num, f32t);
        let denom_f = m.cast(b, Cast::Bitcast, denom, f32t);
        let one_f = m.f32(1.0f32.to_bits());
        let safe_fdiv = m.select(b, g, denom_f, one_f);
        let q_f = m.bin(b, Bin::SDiv, num_f, safe_fdiv);
        let q_fi = m.cast(b, Cast::Bitcast, q_f, i32t);
        let out_f = m.select(b, g, q_fi, old);

        let su = m.bin(b, Bin::Add, out_s, out_u);
        let sum = m.bin(b, Bin::Add, su, out_f);
        m.call(b, writes, vec![sum, z]);
        m.terminate(b, Term::Ret);

        m.optimise(GUARDED | FOLD | REUSE | DEAD);
        assert!(select_operands(&m, safe_sdiv).is_some(), "int SDiv divisor must stay guarded");
        assert!(select_operands(&m, safe_urem).is_some(), "int URem divisor must stay guarded");
        let V::Inst(q_f_id) = q_f else { unreachable!() };
        assert!(matches!(
            m.insts[q_f_id as usize].op,
            Op::Bin(Bin::SDiv, a, b) if a == num_f && b == denom_f
        ));
        m.write();
    }

    #[test]
    fn guarded_demand_opt_in_default_mask_is_127() {
        assert_eq!(GUARDED, 512);
        assert_eq!(DEFAULT, 127);
        assert_eq!(MODULE, 991);
        assert_eq!(ALL, 1023);
        assert_eq!(crate::emit::parse_shader_opt(None), DEFAULT);
        assert_eq!(crate::emit::parse_shader_opt(Some("invalid")), DEFAULT);
        assert_eq!(crate::emit::parse_shader_opt(Some("127")) & GUARDED, 0);
        assert_eq!(crate::emit::parse_shader_opt(Some("512")), GUARDED);
        assert_eq!(crate::emit::parse_shader_opt(Some("639")), DEFAULT | GUARDED);
        assert_eq!(crate::emit::parse_shader_opt(Some("1023")), ALL);
    }

    #[test]
    fn guarded_demand_dead_select_sharing_operand_with_live_arm() {
        // Regression from mihalij's review: outer `select(cond, mid, fallback)` makes
        // inner `mid = select(cond, op(v), v)` dead on the false arm while `v` is also
        // shared by the live fallback arm; backward demand must preserve the live arm.
        let Kit { mut m, b, reads, writes } = kit();
        let (z, k1, k2, k7) = (m.i32(0), m.i32(1), m.i32(2), m.i32(7));
        let r0 = m.call(b, reads, vec![z, k1]);
        let r1 = m.call(b, reads, vec![z, k2]);
        let cond = m.cmp(b, pred::NE, r0, z);
        let v = m.select(b, cond, r1, k7);
        let op_v = m.bin(b, Bin::Add, v, k1);
        let mid = m.select(b, cond, op_v, v);
        let fallback = m.bin(b, Bin::Add, v, k2);
        let outer = m.select(b, cond, mid, fallback);
        m.call(b, writes, vec![outer, z]);
        m.terminate(b, Term::Ret);

        m.optimise(ALL);
        m.write();
        // When `cond == false`, `v == 7`, so `fallback == 9` (must NOT become `r1 + 2`).
        let stored = stores(&m, b);
        assert_eq!(stored.len(), 1);
        let (c, t, f) = select_operands(&m, stored[0][0]).expect("outer select kept");
        assert_eq!(c, cond);
        assert_eq!(m.int_k(f), Some((32, 9)), "false arm must stay 7 + 2 = 9, not r1 + 2");
        let V::Inst(tid) = t else { panic!("expected add(r1, 1) on true arm, got {t:?}") };
        assert!(
            matches!(m.insts[tid as usize].op, Op::Bin(Bin::Add, a, b) if (a == r1 && b == k1) || (a == k1 && b == r1)),
            "true arm must compute r1 + 1, got {:?}",
            m.insts[tid as usize].op
        );
    }

    fn inst_id(v: V) -> u32 {
        match v {
            V::Inst(i) => i,
            _ => panic!("expected an instruction, got {v:?}"),
        }
    }

    fn in_block(m: &Module, b: usize, v: V) -> bool {
        m.blocks[b].body.contains(&inst_id(v))
    }

    /// `entry: CondBr(n > 0, head, exit)`, `head` a one-block loop holding
    /// invariant values that may and may not leave it.
    struct GuardedLoop {
        k: Kit,
        head: usize,
        hoist: Vec<V>,
        stay: Vec<V>,
    }

    fn guarded_loop() -> GuardedLoop {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let cfty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let inp = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", cfty, Some(Attr::ReadOnly), false);
        let wave = k.m.function("dx.op.waveReadLaneFirst.i32", fty, Some(Attr::NoUnwind), false);
        let (k0, k1, k3, k7, k59) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(7), k.m.i32(59));
        let km1 = k.m.i32(u32::MAX);
        let n = k.m.call(k.b, inp, vec![k0, k0]);
        let a = k.m.call(k.b, inp, vec![k1, k0]);
        // May be 0.
        let d = k.m.call(k.b, inp, vec![k1, k1]);
        let enter = k.m.cmp(k.b, pred::IUGT, n, k0);
        let (head, exit) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(enter, head, exit));

        let idx = k.m.phi(head, i32t);
        let acc = k.m.phi(head, i32t);
        let mul = k.m.bin(head, Bin::Mul, a, k3);
        let add = k.m.bin(head, Bin::Add, mul, k7);
        let div_by_3 = k.m.bin(head, Bin::UDiv, add, k3);
        let sdiv_by_3 = k.m.bin(head, Bin::SDiv, add, k3);
        let row = k.m.call(head, cb, vec![k59, k0, k1]);
        let div_by_d = k.m.bin(head, Bin::UDiv, a, d);
        let div_by_0 = k.m.bin(head, Bin::UDiv, a, k0);
        let rem_by_d = k.m.bin(head, Bin::URem, a, d);
        let rem_by_0 = k.m.bin(head, Bin::URem, a, k0);
        let sdiv_by_d = k.m.bin(head, Bin::SDiv, a, d);
        let sdiv_by_0 = k.m.bin(head, Bin::SDiv, a, k0);
        let sdiv_by_m1 = k.m.bin(head, Bin::SDiv, a, km1);
        let read = k.m.call(head, k.reads, vec![k0, k1]);
        let lane = k.m.call(head, wave, vec![a, k1]);
        let mut sum = acc;
        for v in [
            div_by_3, sdiv_by_3, row, div_by_d, div_by_0, rem_by_d, rem_by_0, sdiv_by_d,
            sdiv_by_0, sdiv_by_m1, read, lane,
        ] {
            sum = k.m.bin(head, Bin::Add, sum, v);
        }
        let next_idx = k.m.bin(head, Bin::Add, idx, k1);
        let more = k.m.cmp(head, pred::IULT, next_idx, n);
        k.m.terminate(head, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next_idx, head)]);
        k.m.set_phi(acc, vec![(k0, k.b), (sum, head)]);

        let out = k.m.phi(exit, i32t);
        k.m.set_phi(out, vec![(k0, k.b), (sum, head)]);
        // The loop's only write is after it.
        k.m.call(exit, k.writes, vec![k0, out]);
        k.m.terminate(exit, Term::Ret);
        GuardedLoop {
            k,
            head,
            hoist: vec![mul, add, div_by_3, sdiv_by_3, row],
            // `read`: a buffer read through no view known to be read-only.
            stay: vec![
                div_by_d, div_by_0, rem_by_d, rem_by_0, sdiv_by_d, sdiv_by_0, sdiv_by_m1, read,
                lane,
            ],
        }
    }

    #[test]
    fn licm_hoists_invariants_to_a_split_preheader_and_keeps_faulting_ops() {
        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let entry = k.b;
        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("the entry keeps its conditional branch");
        };
        assert_ne!(ph, head, "a conditional entry gets a preheader of its own");
        assert!(matches!(k.m.blocks[ph].term, Some(Term::Br(h)) if h == head));
        for v in hoist {
            assert!(in_block(&k.m, ph, v), "{v:?} leaves the loop");
            assert!(!in_block(&k.m, head, v));
        }
        for v in stay {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop");
        }
        for &p in &k.m.blocks[head].phis {
            let Op::Phi(inc) = &k.m.insts[p as usize].op else { unreachable!() };
            assert!(inc.iter().any(|&(_, from)| from == ph));
            assert!(!inc.iter().any(|&(_, from)| from == entry));
        }
        k.m.write();
    }

    #[test]
    fn track9c2_wave_uniform_scoped_helper_select_and_negative_phi_select() {
        let mut s = crate::emit::shader::Shader::new(true);
        let b0 = s.entry;
        let b_hdr = s.m.new_block();
        let b_exit = s.m.new_block();
        let (c0, c1) = (s.m.i32(0), s.m.i32(1));
        let i32t = s.t.i32;
        let f32t = s.t.f32;
        let i1t = s.t.i1;
        let i8_0 = s.m.i8(0);
        let undef_i32 = s.m.undef(i32t);
        let tid = s.op(b0, "loadInput.f32", Attr::ReadNone, f32t, 4, &[c0, c0, i8_0, undef_i32]);
        let tid_i = s.m.cast(b0, Cast::Bitcast, tid, i32t);
        let div_cond = s.m.cmp(b0, pred::NE, tid_i, c0);
        let helper = s.op(b0, "isHelperLane.i1", Attr::ReadOnly, i1t, 221, &[]);
        s.m.terminate(b0, Term::CondBr(div_cond, b_hdr, b_exit));

        // Divergent loop header: `phi_v` is divergent -> its `waveReadLaneFirst` MUST stay,
        // while a downstream value computed from `select(isHelperLane, phi_v, wrlf(phi_v))`
        // MUST drop its redundant `select(isHelperLane, y, bitcast(wrlf(bitcast(y))))`!
        let phi_v = s.m.phi(b_hdr, i32t);
        let wrlf_phi = s.op(b_hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[phi_v]);
        let masked_phi = s.m.select(b_hdr, helper, phi_v, wrlf_phi);
        let derived_f = s.m.cast(b_hdr, Cast::Bitcast, masked_phi, f32t);
        let derived_i = s.m.cast(b_hdr, Cast::Bitcast, derived_f, i32t);
        let wrlf_derived = s.op(b_hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[derived_i]);
        let wrlf_derived_f = s.m.cast(b_hdr, Cast::Bitcast, wrlf_derived, f32t);
        let redundant_sel = s.m.select(b_hdr, helper, derived_f, wrlf_derived_f);
        let redundant_i = s.m.cast(b_hdr, Cast::Bitcast, redundant_sel, i32t);

        // NEGATIVE: divergent `select(div_cond2, c0, c1)` (independent of `b0`'s branch
        // condition so `FACTS` cannot fold it) MUST keep its `waveReadLaneFirst`!
        let tid_bit0 = s.m.bin(b0, Bin::And, tid_i, c1);
        let div_cond2 = s.m.cmp(b0, pred::NE, tid_bit0, c0);
        let div_sel = s.m.select(b_hdr, div_cond2, c0, c1);
        let wrlf_div_sel = s.op(b_hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[div_sel]);

        let next_phi = s.m.bin(b_hdr, Bin::Add, redundant_i, wrlf_div_sel);
        s.m.set_phi(phi_v, vec![(tid_i, b0), (next_phi, b_hdr)]);
        let loop_done = s.m.cmp(b_hdr, pred::EQ, next_phi, c0);
        s.m.terminate(b_hdr, Term::CondBr(loop_done, b_exit, b_hdr));

        // After exiting the loop, `wrlf_phi` defined inside `b_hdr` is NO LONGER
        // wave-uniform across reconverging lanes -> `wrlf_after` MUST stay!
        let out_phi = s.m.phi(b_exit, i32t);
        s.m.set_phi(out_phi, vec![(c0, b0), (wrlf_phi, b_hdr)]);
        let wrlf_after = s.op(b_exit, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[out_phi]);
        let out_f = s.m.cast(b_exit, Cast::Bitcast, wrlf_after, f32t);
        s.op(b_exit, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &[c0, c0, i8_0, out_f]);
        s.m.terminate(b_exit, Term::Ret);

        s.m.optimise(ALL);

        let wrlf_count = s
            .m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&id| {
                matches!(
                    &s.m.insts[id as usize].op,
                    Op::Call(f, _) if s.m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.")
                )
            })
            .count();
        assert_eq!(
            wrlf_count, 3,
            "must keep wrlf on divergent phi, divergent select, and post-loop phi (3), while eliminating redundant helper-wrapped wrlf_derived"
        );
        s.m.write();
    }

    #[test]
    fn track9c2_coalesce_blackwell_guard_fdiv_never_zero_and_licm_annotate() {
        // 1. Coalescing across Blackwell OOB guard `0x7fff_ffc0` with disjoint OR (`x << 9 | 64/68`)
        //    and `shift <= CONSTANTS_REACH`, vs negative unbounded ADD.
        let run_coalesce = |use_disjoint_or: bool| -> Vec<u8> {
            let mut m = Module::default();
            let void = m.void();
            let i1t = m.int(1);
            let i8t = m.int(8);
            let i32t = m.int(32);
            let ptr_i8 = m.ptr(i8t);
            let handle = m.named_struct("dx.types.Handle", vec![ptr_i8]);
            let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
            let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let res_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
            let f_bind_ty = m.func_ty(handle, vec![i32t, bind_ty, i32t, i1t]);
            let f_ann_ty = m.func_ty(handle, vec![i32t, handle, props_ty]);
            let f_load_ty = m.func_ty(res_i32, vec![i32t, handle, i32t, i32t, i8t, i32t]);
            let f_store_ty = m.func_ty(void, vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
            let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
            let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
            let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
            let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
            let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);
            let entry = m.func_ty(void, vec![]);
            m.function("main", entry, None, true);
            let b = m.new_block();
            let (c0, c4, c9, c64, c68) = (m.i32(0), m.i32(4), m.i32(9), m.i32(64), m.i32(68));
            let c11 = m.i32(11);
            let c_uav = m.i32(0x100b);
            let c_tbl = m.i32(u32::from(SLOT_TABLES));
            let c_sp = m.i32(u32::from(ROOT_CBV_SPACE));
            let i8_0 = m.i8(0);
            let i8_1 = m.i8(1);
            let mask1 = m.i8(1);
            let mask3 = m.i8(3);
            let mask15 = m.i8(15);
            let b_false = m.bool(false);
            let undef = m.undef(i32t);
            let bind_tbl = m.aggregate(bind_ty, &[c_tbl, c_tbl, c_sp, i8_0]);
            let bind_uav = m.aggregate(bind_ty, &[c0, c0, c0, i8_1]);
            let props_srv = m.aggregate(props_ty, &[c11, c0]);
            let props_uav = m.aggregate(props_ty, &[c_uav, c0]);
            let (op_bind, op_ann, op_load, op_store, op_umin) =
                (m.i32(217), m.i32(216), m.i32(139), m.i32(140), m.i32(40));
            let h_tbl_raw = m.call(b, f_bind, vec![op_bind, bind_tbl, c_tbl, b_false]);
            let h_tbl = m.call(b, f_ann, vec![op_ann, h_tbl_raw, props_srv]);
            let h_uav_raw = m.call(b, f_bind, vec![op_bind, bind_uav, c0, b_false]);
            let h_uav = m.call(b, f_ann, vec![op_ann, h_uav_raw, props_uav]);
            let seed = m.call(b, f_load, vec![op_load, h_tbl, c0, undef, mask3, c4]);
            let raw_x = m.extract(b, seed, 0);
            let raw_s = m.extract(b, seed, 1);
            // Bounded shift `<= CONSTANTS_REACH (0x7fff_0000)`.
            let kmask = m.i32(0x7fff_0000);
            let shift = m.bin(b, Bin::And, raw_s, kmask);
            let base = if use_disjoint_or {
                m.bin(b, Bin::Shl, raw_x, c9)
            } else {
                raw_x
            };
            let g_val = m.i32(0x7fff_ffc0);
            let cap = m.bin(b, Bin::Sub, g_val, shift);
            let off0_in = if use_disjoint_or {
                m.bin(b, Bin::Or, base, c64)
            } else {
                m.bin(b, Bin::Add, base, c64)
            };
            let off1_in = if use_disjoint_or {
                m.bin(b, Bin::Or, base, c68)
            } else {
                m.bin(b, Bin::Add, base, c68)
            };
            let cl0 = m.call(b, f_bin, vec![op_umin, off0_in, cap]);
            let cl1 = m.call(b, f_bin, vec![op_umin, off1_in, cap]);
            let a0 = m.bin(b, Bin::Add, cl0, shift);
            let a1 = m.bin(b, Bin::Add, cl1, shift);
            let l0 = m.call(b, f_load, vec![op_load, h_tbl, a0, undef, mask1, c4]);
            let l1 = m.call(b, f_load, vec![op_load, h_tbl, a1, undef, mask1, c4]);
            let v0 = m.extract(b, l0, 0);
            let v1 = m.extract(b, l1, 0);
            let sum = m.bin(b, Bin::Add, v0, v1);
            m.call(b, f_store, vec![op_store, h_uav, c0, undef, sum, sum, sum, sum, mask15, c4]);
            m.terminate(b, Term::Ret);
            m.optimise(LOADS | DEAD);
            m.write();
            m.blocks[b]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32" => {
                        Some(m.int_k(args[4]).unwrap().1 as u8)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            run_coalesce(true),
            vec![3, 1, 1],
            "arbitrary SRV under 0x7fff_ffc0 guard MUST NOT bypass max_end <= guard (could saturate a 2 GiB SRV)"
        );
        assert_eq!(
            run_coalesce(false),
            vec![3, 1, 1],
            "unbounded Add (x + 64/68) that can wrap u32 MUST NOT coalesce"
        );

        // 2. `simplify_legacy_mul`: `fdiv(1.0, finite)` is never zero (even under FTZ),
        //    whereas `fdiv(1.0, unbounded)` and `fdiv(1.0, f32::MAX)` (subnormal FTZ) MUST keep checks.
        let run_fdiv_lm = |den_kind: u8| -> usize {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let (c0, c1, c4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
            let f0 = s.m.f32(0.0f32.to_bits());
            let f1 = s.m.f32(1.0f32.to_bits());
            let undef = s.m.undef(s.t.i32);
            let mask1 = s.m.i8(1);
            let h_uav = s.root_uav_handle(0);
            let ld = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[h_uav, c0, undef, mask1, c4]);
            let raw_i = s.m.extract(b, ld, 0);
            let raw_f = s.m.cast(b, Cast::Bitcast, raw_i, s.t.f32);
            let den = match den_kind {
                0 => s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[raw_f]), // Saturate -> [0, 1] finite
                1 => raw_f,                                                       // unbounded -> may be Inf/NaN
                _ => s.m.f32(f32::MAX.to_bits()),                                 // 1.0 / f32::MAX is subnormal (FTZ -> 0.0!)
            };
            let inv = s.m.bin(b, Bin::SDiv, f1, den);
            let prod = s.m.bin(b, Bin::Mul, inv, raw_f);
            let z_inv = s.m.cmp(b, pred::OEQ, inv, f0);
            let z_raw = s.m.cmp(b, pred::OEQ, raw_f, f0);
            let either = s.m.bin(b, Bin::Or, z_inv, z_raw);
            let lm = s.m.select(b, either, f0, prod);
            let out_i = s.m.cast(b, Cast::Bitcast, lm, s.t.i32);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, c1, undef, out_i, undef, undef, undef, mask1, c4]);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(ALL);
            s.m.blocks[b]
                .body
                .iter()
                .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Cmp(pred::OEQ, _, _)))
                .count()
        };
        assert_eq!(run_fdiv_lm(0), 1, "fdiv(1.0, Saturate(x)) must drop its dead `inv == 0.0` check (leaving only `raw_f == 0.0`)");
        assert_eq!(run_fdiv_lm(1), 2, "fdiv(1.0, unbounded) MUST keep both `== 0.0` checks");
        assert_eq!(run_fdiv_lm(2), 2, "fdiv(1.0, f32::MAX) is subnormal (FTZ -> 0.0) and MUST keep both `== 0.0` checks");

        // 3. `licm`: `annotateHandle` inside a conditional loop body block hoists to
        //    the loop preheader when its raw handle dominates the preheader.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b_pre = s.entry;
        let b_hdr = s.m.new_block();
        let b_cond = s.m.new_block();
        let b_latch = s.m.new_block();
        let b_exit = s.m.new_block();
        let (c0, c1, c4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let h_uav = s.root_uav_handle(0);
        let i8t = s.m.int(8);
        let bind_ty = s.m.named_struct("dx.types.ResBind", vec![s.t.i32, s.t.i32, s.t.i32, i8t]);
        let props_ty = s.m.named_struct("dx.types.ResourceProperties", vec![s.t.i32, s.t.i32]);
        let i8_0 = s.m.i8(0);
        let b_false = s.m.bool(false);
        let bind = s.m.aggregate(bind_ty, &[c0, c0, c0, i8_0]);
        let raw_srv = s.op(b_pre, "createHandleFromBinding", Attr::ReadNone, s.t.handle, 217, &[bind, c0, b_false]);
        s.m.terminate(b_pre, Term::Br(b_hdr));
        let i_phi = s.m.phi(b_hdr, s.t.i32);
        let acc_phi = s.m.phi(b_hdr, s.t.i32);
        let bit0 = s.m.bin(b_hdr, Bin::And, i_phi, c1);
        let take_cond = s.m.cmp(b_hdr, pred::NE, bit0, c0);
        s.m.terminate(b_hdr, Term::CondBr(take_cond, b_cond, b_latch));
        let c11 = s.m.i32(11);
        let props = s.m.aggregate(props_ty, &[c11, c0]);
        let ann_in_loop = s.op(b_cond, "annotateHandle", Attr::ReadNone, s.t.handle, 216, &[raw_srv, props]);
        let ld = s.op(b_cond, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret_i32, 139, &[ann_in_loop, i_phi, undef, mask1, c4]);
        let v_ld = s.m.extract(b_cond, ld, 0);
        let acc_cond = s.m.bin(b_cond, Bin::Add, acc_phi, v_ld);
        s.m.terminate(b_cond, Term::Br(b_latch));
        let acc_next = s.m.phi(b_latch, s.t.i32);
        s.m.set_phi(acc_next, vec![(acc_phi, b_hdr), (acc_cond, b_cond)]);
        let i_next = s.m.bin(b_latch, Bin::Add, i_phi, c1);
        s.m.set_phi(i_phi, vec![(c0, b_pre), (i_next, b_latch)]);
        s.m.set_phi(acc_phi, vec![(c0, b_pre), (acc_next, b_latch)]);
        let done = s.m.cmp(b_latch, pred::IUGE, i_next, c4);
        s.m.terminate(b_latch, Term::CondBr(done, b_exit, b_hdr));
        s.op(b_exit, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, c0, undef, acc_next, undef, undef, undef, mask1, c4]);
        s.m.terminate(b_exit, Term::Ret);
        s.m.optimise(ALL);
        let ann_in_pre = s.m.blocks[b_pre].body.iter().any(|&id| {
            matches!(&s.m.insts[id as usize].op, Op::Call(f, args) if s.m.funcs[*f as usize].name == "dx.op.annotateHandle" && args.get(1) == Some(&raw_srv))
        });
        let ann_still_in_cond = s.m.blocks[b_cond].body.iter().any(|&id| {
            matches!(&s.m.insts[id as usize].op, Op::Call(f, _) if s.m.funcs[*f as usize].name == "dx.op.annotateHandle")
        });
        assert!(
            !ann_in_pre && ann_still_in_cond,
            "conditional loop block annotateHandle MUST NOT hoist to preheader (preserves Blackwell sibling-diamond safety)"
        );
        s.m.write();
    }

    #[test]
    fn licm_bit_off_leaves_loops_as_main_does() {
        assert_eq!(LICM, 256);
        assert_eq!(MODULE, 991);
        assert_eq!(DEFAULT, 127);
        assert_eq!(ALL, 1023);
        assert_eq!(ALL & !(HOIST | LICM | GUARDED), 127);
        assert_eq!(crate::emit::parse_shader_opt(Some("127")) & LICM, 0);
        assert_eq!(crate::emit::parse_shader_opt(Some("256")), LICM);
        assert_eq!(crate::emit::parse_shader_opt(Some("383")), DEFAULT | LICM);
        assert_eq!(crate::emit::parse_shader_opt(Some("1023")), ALL);
        assert_eq!(crate::emit::parse_shader_opt(None), DEFAULT);
        assert_eq!(crate::emit::parse_shader_opt(Some("invalid")), DEFAULT);

        // A/B `127` vs `383` on a hoistable loop: bit off adds no preheader and
        // leaves invariants inside the loop; bit on hoists them.
        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let blocks = k.m.blocks.len();
        k.m.optimise(127);
        assert_eq!(k.m.blocks.len(), blocks);
        for v in hoist.into_iter().chain(stay) {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop under 127");
        }
        let bytes_off = k.m.write();

        let GuardedLoop { mut k, head, hoist, stay } = guarded_loop();
        let entry = k.b;
        k.m.optimise(383);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[entry].term else {
            panic!("the entry keeps its conditional branch");
        };
        assert_ne!(ph, head);
        for v in hoist {
            assert!(in_block(&k.m, ph, v), "{v:?} leaves the loop under 383");
            assert!(!in_block(&k.m, head, v));
        }
        for v in stay {
            assert!(in_block(&k.m, head, v), "{v:?} stays in the loop under 383");
        }
        let bytes_on = k.m.write();
        assert_ne!(bytes_off, bytes_on);

        // Without a loop (including a 2-hop constant-table load) the bit changes nothing.
        let build = || {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1, k3) = (k.m.i32(0), k.m.i32(1), k.m.i32(3));
            let row_ty = k.m.array(2, i32t);
            let mat_ty = k.m.array(2, row_ty);
            let r0 = k.m.aggregate(row_ty, &[k0, k1]);
            let r1 = k.m.aggregate(row_ty, &[k1, k3]);
            let mat_init = k.m.aggregate(mat_ty, &[r0, r1]);
            let mat = k.m.constant_global("mat", mat_init);
            let x = k.m.call(k.b, k.reads, vec![k0, k1]);
            let row_p = k.m.element(k.b, mat, x);
            let elem_p = k.m.element(k.b, row_p, k1);
            let ld1 = k.m.load(k.b, elem_p);
            let c = k.m.cmp(k.b, pred::IULT, x, k3);
            let (t, f, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::CondBr(c, t, f));
            let a = k.m.bin(t, Bin::Mul, x, k3);
            let b = k.m.bin(f, Bin::Add, x, k1);
            k.m.terminate(t, Term::Br(join));
            k.m.terminate(f, Term::Br(join));
            let p = k.m.phi(join, i32t);
            k.m.set_phi(p, vec![(a, t), (b, f)]);
            let y = k.m.call(join, k.reads, vec![k0, k1]);
            let ld2 = k.m.load(join, elem_p);
            let s0 = k.m.bin(join, Bin::Add, p, y);
            let s1 = k.m.bin(join, Bin::Add, s0, ld1);
            let s2 = k.m.bin(join, Bin::Add, s1, ld2);
            k.m.call(join, k.writes, vec![k0, s2]);
            k.m.terminate(join, Term::Ret);
            k.m
        };
        let (mut on, mut off) = (build(), build());
        on.optimise(383);
        off.optimise(127);
        assert_eq!(on.write(), off.write());
    }

    #[test]
    fn licm_speculates_only_bounded_constant_rows_and_tables_out_of_branches() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let (k0, k1, k2, k3, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(3), k.m.i32(4));
        let (k59, k4095, k4096) = (k.m.i32(59), k.m.i32(4095), k.m.i32(4096));
        let arr = k.m.array(4, i32t);
        let init = k.m.aggregate(arr, &[k0, k1, k2, k3]);
        let tbl = k.m.constant_global("tbl", init);
        let handle = k.m.call(k.b, k.reads, vec![k2, k0]);
        let cond = k.m.call(k.b, k.reads, vec![k1, k0]);
        let dynamic = k.m.call(k.b, k.reads, vec![k3, k0]);
        let p_in = k.m.element(k.b, tbl, k2);
        let p_out = k.m.element(k.b, tbl, k4);
        let p_dyn = k.m.element(k.b, tbl, dynamic);
        let (head, guarded, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let idx = k.m.phi(head, i32t);
        let has = k.m.cmp(head, pred::NE, cond, k0);
        k.m.terminate(head, Term::CondBr(has, guarded, latch));
        let row_3 = k.m.call(guarded, cb, vec![k59, handle, k3]);
        let row_last = k.m.call(guarded, cb, vec![k59, handle, k4095]);
        let row_past = k.m.call(guarded, cb, vec![k59, handle, k4096]);
        let row_dyn = k.m.call(guarded, cb, vec![k59, handle, dynamic]);
        let row_idx = k.m.call(guarded, cb, vec![k59, handle, idx]);
        let ld_in = k.m.load(guarded, p_in);
        let ld_out = k.m.load(guarded, p_out);
        let ld_dyn = k.m.load(guarded, p_dyn);
        let mut sum = idx;
        for v in [row_3, row_last, row_past, row_dyn, row_idx, ld_in, ld_out, ld_dyn] {
            sum = k.m.bin(guarded, Bin::Add, sum, v);
        }
        k.m.call(guarded, k.writes, vec![idx, sum]);
        k.m.terminate(guarded, Term::Br(latch));
        let next = k.m.bin(latch, Bin::Add, idx, k1);
        let more = k.m.cmp(latch, pred::IULT, next, k4);
        k.m.terminate(latch, Term::CondBr(more, head, exit));
        k.m.set_phi(idx, vec![(k0, k.b), (next, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        assert!(in_block(&k.m, k.b, ld_in), "{ld_in:?} leaves the branch and the loop");
        for v in [row_3, row_last, row_past, row_dyn, row_idx, ld_out, ld_dyn] {
            assert!(in_block(&k.m, guarded, v), "{v:?} stays behind the branch");
        }
        k.m.write();
    }

    #[test]
    fn licm_stops_at_a_discard() {
        let mut k = kit();
        let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
        let dty = k.m.func_ty(void, vec![i32t, i1t]);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        k.m.ptr(dty);
        let discard = k.m.function("dx.op.discard", dty, Some(Attr::NoUnwind), false);
        let cb = k.m.function("dx.op.cbufferLoadLegacy.i32", fty, Some(Attr::ReadOnly), false);
        let arr = k.m.array(4, i32t);
        let init = k.m.undef(arr);
        let tbl = k.m.constant_global("tbl", init);
        let (k0, k1, k4, k59, k82) = (k.m.i32(0), k.m.i32(1), k.m.i32(4), k.m.i32(59), k.m.i32(82));
        let dynamic = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bad = k.m.cmp(k.b, pred::IUGE, dynamic, k4);
        let p_dyn = k.m.element(k.b, tbl, dynamic);
        let (head, body, exit) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iter = k.m.phi(head, i32t);
        let before = k.m.call(head, cb, vec![k59, k0, dynamic]);
        k.m.call(head, discard, vec![k82, bad]);
        let after = k.m.call(head, cb, vec![k59, k0, dynamic]);
        let ld_after = k.m.load(head, p_dyn);
        k.m.terminate(head, Term::Br(body));
        let in_body = k.m.call(body, cb, vec![k59, k0, dynamic]);
        let mut sum = iter;
        for v in [before, after, ld_after, in_body] {
            sum = k.m.bin(body, Bin::Add, sum, v);
        }
        k.m.call(body, k.writes, vec![iter, sum]);
        let next = k.m.bin(body, Bin::Add, iter, k1);
        let more = k.m.cmp(body, pred::IULT, next, k4);
        k.m.terminate(body, Term::CondBr(more, head, exit));
        k.m.set_phi(iter, vec![(k0, k.b), (next, body)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        // Every entry into the loop reads the row before the discard.
        assert!(in_block(&k.m, k.b, before));
        assert!(in_block(&k.m, head, after));
        assert!(in_block(&k.m, head, ld_after));
        assert!(in_block(&k.m, body, in_body));
        k.m.write();
    }

    #[test]
    fn licm_hoists_reads_only_of_read_only_views_out_of_loops_that_write_nothing() {
        #[derive(Clone, Copy)]
        enum View {
            Srv,
            Uav,
            SlotMemory,
            HeapSrv,
        }
        #[derive(Clone, Copy)]
        enum SideEffect {
            None,
            StoreCall,
            Barrier,
            LdsStore,
            LdsAtomic,
        }
        let build = |view: View, side: SideEffect| {
            let mut k = kit();
            let (i32t, i1t, void) = (k.m.int(32), k.m.int(1), k.m.void());
            let props_ty = k.m.named_struct("dx.types.ResProps", vec![i32t, i32t]);
            let bind_ty = k.m.named_struct("dx.types.ResBind", vec![i32t; 4]);
            let mk_ty = k.m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
            let heap_ty = k.m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
            let ann_ty = k.m.func_ty(i32t, vec![i32t, i32t, props_ty]);
            let bar_ty = k.m.func_ty(void, vec![i32t, i32t]);
            k.m.ptr(bar_ty);
            let mk = k.m.function("dx.op.createHandleFromBinding", mk_ty, Some(Attr::ReadNone), false);
            let mk_heap = k.m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
            let ann = k.m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
            let barrier = k.m.function("dx.op.barrier", bar_ty, Some(Attr::NoUnwind), false);
            let arr = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr, 3);
            let (k0, k1, k4, k80, k216, k217) = (
                k.m.i32(0),
                k.m.i32(1),
                k.m.i32(4),
                k.m.i32(80),
                k.m.i32(216),
                k.m.i32(217),
            );
            let no = k.m.bool(false);
            let bind = match view {
                View::SlotMemory => {
                    let slot = k.m.i32(u32::from(SLOT_MEMORY));
                    let space = k.m.i32(ROOT_CBV_SPACE);
                    k.m.aggregate(bind_ty, &[slot, slot, space, k0])
                }
                View::Srv | View::Uav | View::HeapSrv => k.m.aggregate(bind_ty, &[k0, k0, k0, k0]),
            };
            // A raw buffer SRV, or the same as a UAV.
            let kind = k.m.i32(match view {
                View::Uav => 0x100b,
                View::Srv | View::SlotMemory | View::HeapSrv => 11,
            });
            let props = k.m.aggregate(props_ty, &[kind, k0]);
            let h = match view {
                View::HeapSrv => {
                    let k218 = k.m.i32(218);
                    k.m.call(k.b, mk_heap, vec![k218, k0, no, no])
                }
                _ => k.m.call(k.b, mk, vec![k217, bind, k0, no]),
            };
            let ah = k.m.call(k.b, ann, vec![k216, h, props]);
            let (head, exit) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(k.b, Term::Br(head));
            let iter = k.m.phi(head, i32t);
            let read = k.m.call(head, k.reads, vec![k1, ah]);
            let p = k.m.element(head, lds, k0);
            let shared = k.m.load(head, p);
            match side {
                SideEffect::None => {}
                SideEffect::StoreCall => {
                    k.m.call(head, k.writes, vec![k0, read]);
                }
                SideEffect::Barrier => {
                    k.m.call(head, barrier, vec![k80, k1]);
                }
                SideEffect::LdsStore => {
                    k.m.store(head, p, read);
                }
                SideEffect::LdsAtomic => {
                    k.m.atomic(head, super::super::Rmw::Add, p, k1);
                }
            }
            let next = k.m.bin(head, Bin::Add, iter, k1);
            let more = k.m.cmp(head, pred::IULT, next, k4);
            k.m.terminate(head, Term::CondBr(more, head, exit));
            k.m.set_phi(iter, vec![(k0, k.b), (next, head)]);
            let s = k.m.bin(exit, Bin::Add, read, shared);
            k.m.call(exit, k.writes, vec![k0, s]);
            k.m.terminate(exit, Term::Ret);
            let entry = k.b;
            k.m.optimise(LICM);
            (k.m, entry, head, read, shared)
        };
        let (m, entry, head, read, shared) = build(View::Srv, SideEffect::None);
        assert!(in_block(&m, entry, read));
        // Group-shared memory other threads write stays.
        assert!(in_block(&m, head, shared));
        m.write();
        for (view, side) in [
            (View::Uav, SideEffect::None),
            (View::SlotMemory, SideEffect::None),
            (View::HeapSrv, SideEffect::None),
            (View::Srv, SideEffect::StoreCall),
            (View::Srv, SideEffect::Barrier),
            (View::Srv, SideEffect::LdsStore),
            (View::Srv, SideEffect::LdsAtomic),
        ] {
            let (m, _, head, read, _) = build(view, side);
            assert!(in_block(&m, head, read));
            m.write();
        }
    }

    #[test]
    fn licm_hoists_through_nested_loops_and_their_split_preheaders() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k3, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(3), k.m.i32(4));
        let a = k.m.call(k.b, k.reads, vec![k0, k1]);
        let (outer, inner, latch, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(outer));
        let i = k.m.phi(outer, i32t);
        // The inner loop is entered conditionally.
        let odd = k.m.bin(outer, Bin::And, i, k1);
        let enter = k.m.cmp(outer, pred::NE, odd, k0);
        k.m.terminate(outer, Term::CondBr(enter, inner, latch));
        let j = k.m.phi(inner, i32t);
        let inv = k.m.bin(inner, Bin::Mul, a, k3);
        let by_i = k.m.bin(inner, Bin::Mul, i, k3);
        let s0 = k.m.bin(inner, Bin::Add, j, inv);
        let s1 = k.m.bin(inner, Bin::Add, s0, by_i);
        k.m.call(inner, k.writes, vec![j, s1]);
        let next_j = k.m.bin(inner, Bin::Add, j, k1);
        let more_j = k.m.cmp(inner, pred::IULT, next_j, k4);
        k.m.terminate(inner, Term::CondBr(more_j, inner, latch));
        k.m.set_phi(j, vec![(k0, outer), (next_j, inner)]);
        let next_i = k.m.bin(latch, Bin::Add, i, k1);
        let more_i = k.m.cmp(latch, pred::IULT, next_i, k4);
        k.m.terminate(latch, Term::CondBr(more_i, outer, exit));
        k.m.set_phi(i, vec![(k0, k.b), (next_i, latch)]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(LICM);
        let Some(Term::CondBr(_, ph, _)) = k.m.blocks[outer].term else {
            panic!("the outer header keeps its conditional branch");
        };
        assert_ne!(ph, inner);
        // Invariant in both loops: before the outer one.
        assert!(in_block(&k.m, k.b, inv));
        // Invariant in the inner loop only: in its preheader, inside the outer.
        assert!(in_block(&k.m, ph, by_i));
        k.m.write();
    }
}

#[cfg(test)]
mod legacy_mul_fold_tests {
    use super::*;
    use crate::emit::shader::Shader;

    fn emit_legacy_mul(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let az = s.m.cmp(b, pred::OEQ, a, zero);
        let bz = s.m.cmp(b, pred::OEQ, b_val, zero);
        let z = s.m.bin(b, Bin::Or, az, bz);
        s.m.select(b, z, zero, m)
    }

    fn emit_legacy_mul_fmin(s: &mut Shader, b: usize, a: V, b_val: V) -> V {
        let f32t = s.t.f32;
        let zero = s.m.f32(0);
        let m = s.m.bin(b, Bin::Mul, a, b_val);
        let fa = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[a]);
        let fb = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[b_val]);
        let mn = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[fa, fb]);
        let z = s.m.cmp(b, pred::OEQ, mn, zero);
        s.m.select(b, z, zero, m)
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    fn sink_f32(s: &mut Shader, b: usize, val: V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let h = s.root_uav_handle(1);
        let bits = s.m.cast(b, Cast::Bitcast, val, i32t);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(1);
        let four = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, undef, bits, undef, undef, undef, mask, four],
        );
    }

    fn load_two_u32s(s: &mut Shader, b: usize) -> (V, V) {
        let i32t = s.t.i32;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let h = s.root_srv_handle(0);
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(3);
        let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
        let r = s.op(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            res_i32,
            139,
            &[h, zero, undef, mask, four],
        );
        (s.m.extract(b, r, 0), s.m.extract(b, r, 1))
    }

    #[test]
    fn bit_exact_oracle_under_ftz0_and_ftz1() {
        let flush = |bits: u32, ftz: bool| -> u32 {
            if ftz && (bits & 0x7f80_0000) == 0 && (bits & 0x007f_ffff) != 0 {
                bits & 0x8000_0000
            } else {
                bits
            }
        };
        let eval_mul = |a_bits: u32, b_bits: u32, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            flush((a * b).to_bits(), ftz)
        };
        let eval_mleg = |a_bits: u32, b_bits: u32, single: bool, ftz: bool| -> u32 {
            let a = f32::from_bits(flush(a_bits, ftz));
            let b = f32::from_bits(flush(b_bits, ftz));
            let zero = if single { a == 0.0 } else { a == 0.0 || b == 0.0 };
            if zero { 0u32 } else { eval_mul(a_bits, b_bits, ftz) }
        };
        let sample_bits: &[u32] = &[
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // +min subnormal
            0x8000_0001, // -min subnormal
            0x007f_ffff, // +max subnormal
            0x807f_ffff, // -max subnormal
            0x0080_0000, // +MIN_POSITIVE
            0x8080_0000, // -MIN_POSITIVE
            0x3f00_0000, // +0.5
            0xbf00_0000, // -0.5
            0x3f80_0000, // +1.0
            0xbf80_0000, // -1.0
            0x4000_0000, // +2.0
            0x7f7f_ffff, // +MAX
            0xff7f_ffff, // -MAX
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0000, // qNaN
            0x7f80_0001, // sNaN
        ];
        let is_nonneg_finite = |bits: u32| (bits >> 31) == 0 && (bits & 0x7f80_0000) < 0x7f80_0000;
        let is_pos_normal = |bits: u32| (0x0080_0000..0x7f80_0000).contains(&bits);
        let is_nonneg_or_nan = |bits: u32| {
            let f = f32::from_bits(bits);
            f.is_nan() || (bits >> 31) == 0
        };

        for ftz in [false, true] {
            for &a in sample_bits {
                // Rule 0: squaring (`a == b`), both single and two-factor guard.
                for single in [false, true] {
                    assert_eq!(
                        eval_mleg(a, a, single, ftz),
                        eval_mul(a, a, ftz),
                        "square a={a:#010x} single={single} ftz={ftz}"
                    );
                }
                for &b in sample_bits {
                    // Rule 1: both finite and nonneg_zero.
                    if is_nonneg_finite(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "both_nonneg_finite a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 2: one strictly positive normal constant, other nonneg_zero (may be +Inf/NaN).
                    if is_pos_normal(a) && is_nonneg_or_nan(b) {
                        assert_eq!(
                            eval_mleg(a, b, false, ftz),
                            eval_mul(a, b, ftz),
                            "pos_const_nonneg a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                    // Rule 3: single-factor guard on `a` (nonneg_zero, may be +Inf/NaN) and `b` finite nonneg_zero.
                    if is_nonneg_or_nan(a) && is_nonneg_finite(b) {
                        assert_eq!(
                            eval_mleg(a, b, true, ftz),
                            eval_mul(a, b, ftz),
                            "single_guard a={a:#010x} b={b:#010x} ftz={ftz}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn undef_uses_do_not_prove_a_square() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let undef = s.m.undef(s.t.f32);
        let product = s.m.bin(b, Bin::Mul, undef, undef);
        let half = s.m.f32(0.5f32.to_bits());
        assert!(!s.m.legacy_product_is_exact(undef, undef, None));
        assert!(!s.m.legacy_product_is_exact(product, half, Some(product)));

        let (xi, _) = load_two_u32s(&mut s, b);
        let x = s.m.cast(b, Cast::Bitcast, xi, s.t.f32);
        assert!(s.m.legacy_product_is_exact(x, x, None));
    }

    #[test]
    fn undef_select_keeps_the_legacy_square_guard() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let cond = s.m.undef(s.t.i1);
        let pos = s.m.f32(0);
        let neg = s.m.f32(0x8000_0000);
        let x = s.m.select(b, cond, pos, neg);
        let square = s.m.bin(b, Bin::Mul, x, x);
        let half = s.m.f32(0.5f32.to_bits());
        assert!(!s.m.legacy_product_is_exact(square, half, Some(square)));
        let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
        assert!(!s.m.legacy_product_is_exact(sat, sat, None));
        let out = emit_legacy_mul(&mut s, b, x, x);
        sink_f32(&mut s, b, out);
        s.m.terminate(b, Term::Ret);

        // Independent choices of +0 and -0 multiply to -0, but both compare equal to zero.
        s.m.optimise(FOLD | DEAD);
        assert_eq!(count_selects(&s.m), 2, "both the sign choice and zero guard must survive");
    }

    #[test]
    fn only_defined_raw_load_lanes_prove_a_square() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        for (addr, lane, expected) in [(zero, 0, true), (zero, 1, false), (undef, 0, false)] {
            let load = s.raw_buffer_load_i32(b, h, addr, 1, 4, true);
            let word = s.m.extract(b, load, lane);
            let x = s.m.cast(b, Cast::Bitcast, word, s.t.f32);
            assert_eq!(s.m.legacy_product_is_exact(x, x, None), expected, "{addr:?} lane {lane}");
        }
    }

    #[test]
    fn float_loads_and_arithmetic_require_defined_inputs_to_prove_a_square() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let h = s.root_srv_handle(0);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask = s.m.i8(1);
        let align = s.m.i32(4);
        let load = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h, zero, undef, mask, align],
        );
        let denominator = s.m.f32(2f32.to_bits());
        let signed = s.m.cast(b, Cast::SiToFp, zero, s.t.f32);
        for lane in [0, 1] {
            let value = s.m.extract(b, load, lane);
            let diff = s.m.bin(b, Bin::Sub, signed, value);
            let product = s.m.bin(b, Bin::Mul, diff, value);
            let div = s.m.bin(b, Bin::SDiv, product, denominator);
            assert_eq!(s.m.is_legacy_square(div, div), lane == 0);
        }
        let int_div = s.m.bin(b, Bin::SDiv, align, zero);
        assert!(!s.m.is_legacy_square(int_div, int_div));
    }

    #[test]
    fn shared_inputs_consume_one_proof_slot_per_instruction() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let (xi, _) = load_two_u32s(&mut s, b);
        let mut x = s.m.cast(s.entry, Cast::UiToFp, xi, s.t.f32);
        for _ in 0..5 {
            x = s.m.bin(s.entry, Bin::Add, x, x);
        }
        assert!(s.m.float_nonneg_info(x).nonneg_zero);
        let wider = s.m.bin(s.entry, Bin::Add, x, x);
        assert!(s.m.float_nonneg_info(wider).nonneg_zero);
        assert!(s.m.is_legacy_square(wider, wider));
        let mut memo = ProofMemo::new();
        assert!(s.m.float_nonneg_rec(wider, 8, &mut memo).nonneg_zero);
        assert_eq!(memo.len, 7, "one conversion and six additions");
        let mut deep = wider;
        for _ in 0..32 {
            deep = s.m.bin(b, Bin::Add, deep, deep);
        }
        assert!(!s.m.float_nonneg_info(deep).nonneg_zero);
        assert!(!s.m.is_legacy_square(deep, deep));
    }

    #[test]
    fn phi_and_select_require_every_arm_and_cycles_do_not_prove_a_square() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ty = s.t.f32;
        let one = s.m.f32(1f32.to_bits());
        let minus_zero = s.m.f32((-0f32).to_bits());
        let (x, y) = load_two_u32s(&mut s, b);
        let cond = s.m.cmp(b, pred::EQ, x, y);
        let positive = s.m.cast(b, Cast::UiToFp, x, ty);
        let select = s.m.select(b, cond, one, positive);
        assert!(s.m.float_nonneg_info(select).nonneg_zero);
        assert!(s.m.is_legacy_square(select, select));
        let signed = s.m.select(b, cond, one, minus_zero);
        assert!(!s.m.float_nonneg_info(signed).nonneg_zero);
        let phi = s.m.phi(b, ty);
        s.m.set_phi(phi, vec![(one, 0), (positive, 1)]);
        assert!(s.m.float_nonneg_info(phi).nonneg_zero);
        assert!(s.m.is_legacy_square(phi, phi));
        let undef = s.m.undef(ty);
        let tainted = s.m.phi(b, ty);
        s.m.set_phi(tainted, vec![(one, 0), (undef, 1)]);
        assert!(!s.m.is_legacy_square(tainted, tainted));
        let cycle = s.m.phi(b, ty);
        s.m.set_phi(cycle, vec![(one, 0), (cycle, 1)]);
        assert!(!s.m.float_nonneg_info(cycle).nonneg_zero);
        assert!(!s.m.is_legacy_square(cycle, cycle));
        for n in [8, 9] {
            let many = s.m.phi(b, ty);
            s.m.set_phi(many, (0..n).map(|i| (one, i)).collect());
            assert_eq!(s.m.float_nonneg_info(many).nonneg_zero, n == 8);
            assert_eq!(s.m.is_legacy_square(many, many), n == 8);
        }
    }

    #[test]
    fn clamp_needs_a_strictly_positive_lower_limit_to_exclude_negative_zero() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ty = s.t.f32;
        let (bits, _) = load_two_u32s(&mut s, b);
        let x = s.m.cast(b, Cast::Bitcast, bits, ty);
        let one = s.m.f32(1f32.to_bits());
        for lo in [0.0f32, 0.25] {
            let lower = s.m.f32(lo.to_bits());
            let high = s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[x, one]);
            let low = s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[x, lower]);
            for clamp in [
                s.op(b, "binary.f32", Attr::ReadNone, ty, 35, &[lower, high]),
                s.op(b, "binary.f32", Attr::ReadNone, ty, 36, &[low, one]),
            ] {
                let proof = s.m.float_nonneg_info(clamp);
                assert_eq!(proof.bound, Some(0.0));
                assert_eq!(proof.nonneg_zero, lo > 0.0);
                assert_eq!(proof.unit_interval, lo > 0.0);
            }
        }
    }

    #[test]
    fn trig_mad_and_bitcasts_keep_sign_and_range_proofs_separate() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ty = s.t.f32;
        let (bits, _) = load_two_u32s(&mut s, b);
        let f = s.m.cast(b, Cast::UiToFp, bits, ty);
        let word = s.m.cast(b, Cast::Bitcast, f, s.t.i32);
        let round_trip = s.m.cast(b, Cast::Bitcast, word, ty);
        assert!(s.m.float_nonneg_info(round_trip).nonneg_zero);
        let unknown = s.m.cast(b, Cast::Bitcast, bits, ty);
        assert!(!s.m.float_nonneg_info(unknown).nonneg_zero);
        let neg = s.m.f32((-1f32).to_bits());
        for op in [12, 13] {
            let trig = s.op(b, "unary.f32", Attr::ReadNone, ty, op, &[f]);
            let proof = s.m.float_nonneg_info(trig);
            assert_eq!(proof.bound, Some(0.0));
            assert!(!proof.nonneg_zero);
            let unbounded = s.op(b, "unary.f32", Attr::ReadNone, ty, op, &[unknown]);
            assert!(s.m.float_nonneg_info(unbounded).bound.is_none());
            for addend in [f, neg] {
                let mad = s.op(b, "tertiary.f32", Attr::ReadNone, ty, 46, &[trig, trig, addend]);
                let result = s.m.float_nonneg_info(mad);
                assert!(result.bound.is_some());
                assert_eq!(result.nonneg_zero, addend == f);
            }
        }
    }

    #[test]
    fn shifts_need_an_in_range_constant_count_for_a_stable_square() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let (bits, _) = load_two_u32s(&mut s, b);
        for n in [0, 31, 32, 33] {
            let count = s.m.i32(n);
            for op in [Bin::Shl, Bin::LShr] {
                let shifted = s.m.bin(b, op, bits, count);
                let value = s.m.cast(b, Cast::Bitcast, shifted, s.t.f32);
                assert_eq!(s.m.is_legacy_square(value, value), n < 32);
            }
        }
    }

    #[test]
    fn saturate_literal_zero_keeps_its_sign_through_a_single_guard() {
        for (bits, expected_guards) in [(0x8000_0000, 1), (0, 0)] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let x = s.m.f32(bits);
            let sat = s.op(b, "unary.f32", Attr::ReadNone, s.t.f32, 7, &[x]);
            let zero = s.m.f32(0);
            let half = s.m.f32(0.5f32.to_bits());
            let product = s.m.bin(b, Bin::Mul, half, sat);
            let cond = s.m.cmp(b, pred::OEQ, zero, sat);
            let out = s.m.select(b, cond, zero, product);
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), expected_guards, "Saturate({bits:#010x})");
        }
    }

    #[test]
    fn saturate_keeps_signed_zero_guards() {
        // DXC's min(x, 1) then max(result, 0) may keep the first operand
        // on a tie. The guard compares equal but the product has bit 31 set.
        let x = f32::from_bits(0x8000_0000);
        let product = x * 0.5;
        assert_eq!(product.to_bits(), 0x8000_0000);
        assert_eq!((if x == 0.0 { 0.0 } else { product }).to_bits(), 0);

        for case in ["half", "both", "inverse", "exp", "abs", "square"] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let ty = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let x = s.m.cast(b, Cast::Bitcast, xi, ty);
            let y = s.m.cast(b, Cast::Bitcast, yi, ty);
            let sx = s.op(b, "unary.f32", Attr::ReadNone, ty, 7, &[x]);
            let sy = s.op(b, "unary.f32", Attr::ReadNone, ty, 7, &[y]);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let (a, other, guards) = match case {
                "half" => (sx, half, 1),
                "both" => (sx, sy, 1),
                "inverse" => (s.m.bin(b, Bin::Sub, one, sx), sy, 1),
                "exp" => (s.op(b, "unary.f32", Attr::ReadNone, ty, 21, &[sx]), sy, 1),
                "abs" => (s.op(b, "unary.f32", Attr::ReadNone, ty, 6, &[sx]), half, 0),
                _ => (sx, sx, 0),
            };
            let out = emit_legacy_mul(&mut s, b, a, other);
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), guards, "{case}");
        }
    }

    #[test]
    fn saturate_proves_range_separately_from_zero_sign() {
        let mut s = Shader::new(false);
        let b = s.entry;
        let ty = s.t.f32;
        for (bits, clear_sign) in [
            (0x8000_0000, false), // -0
            (0x8000_0001, false), // can flush to -0
            (0x0000_0000, true),
            (0x3f00_0000, true),
            (0x7f80_0000, true), // +Inf clamps to 1
            (0xff80_0000, false), // no sign proof required
            (0x7fc0_0000, false), // no sign proof required
        ] {
            let x = s.m.f32(bits);
            let sat = s.op(b, "unary.f32", Attr::ReadNone, ty, 7, &[x]);
            let p = s.m.float_nonneg_info(sat);
            assert_eq!(p.bound, Some(0.0), "{bits:#x}");
            assert!(p.unit_interval, "{bits:#x}");
            assert_eq!(p.nonneg_zero, clear_sign, "{bits:#x}");
        }
    }

    #[test]
    fn folds_all_bit_exact_positive_cases() {
        let run_case = |kind: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[xf]);
            let abs_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[yf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[abs_y]);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            let half = s.m.f32(0.5f32.to_bits());
            let one = s.m.f32(1.0f32.to_bits());
            let two = s.m.f32(2.0f32.to_bits());

            let out = match kind {
                // 0: Both saturates have an independent sign proof.
                0 => {
                    let sx = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[abs_x]);
                    emit_legacy_mul(&mut s, b, sx, sat_y)
                }
                // 1: (1.0 - saturate(x)) * saturate(abs(y))
                1 => {
                    let inv = s.m.bin(b, Bin::Sub, one, sat_x);
                    emit_legacy_mul(&mut s, b, inv, sat_y)
                }
                // 2: FAbs(x) * 0.5 (single-factor guard after const-fold of 0.5 == 0.0)
                2 => emit_legacy_mul(&mut s, b, abs_x, half),
                // 3: UiToFp(u32) * 2.0
                3 => {
                    let u = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, u, two)
                }
                // 4: Sqrt(FAbs(x)) * 0.5
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[abs_x]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Exp(saturate(x)) * saturate(abs(y))
                5 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[sat_x]);
                    emit_legacy_mul(&mut s, b, ex, sat_y)
                }
                // 6: FMax(x, 0.001) * 0.5
                6 => {
                    let eps = s.m.f32(0.001f32.to_bits());
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, eps]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 7: (x * x) * 2.0
                7 => {
                    let sq = s.m.bin(b, Bin::Mul, xf, xf);
                    emit_legacy_mul(&mut s, b, sq, two)
                }
                // 8: divide two converted unsigned inputs' first factor by 255.
                8 => {
                    let numerator = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    let factor = s.m.cast(b, Cast::UiToFp, yi, f32t);
                    let k255 = s.m.f32(255.0f32.to_bits());
                    let q = s.m.bin(b, Bin::SDiv, numerator, k255);
                    emit_legacy_mul(&mut s, b, q, factor)
                }
                // 9: squaring `mleg(xf, xf)` (e.g. equal factors after CSE)
                9 => emit_legacy_mul(&mut s, b, xf, xf),
                // 10: Rsqrt(FAbs(x)) * 0.5 (unbounded nonneg_zero with positive normal const)
                _ => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[abs_x]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for kind in 0..=10u8 {
            assert_eq!(run_case(kind), 0, "positive case {kind} must fold away select");
        }
    }

    #[test]
    fn refuses_all_unsafe_neg_zero_subnormal_inf_nan_traps() {
        let run_trap = |trap: u8| -> usize {
            let mut s = Shader::new(false);
            let b = s.entry;
            let f32t = s.t.f32;
            let (xi, yi) = load_two_u32s(&mut s, b);
            let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
            let yf = s.m.cast(b, Cast::Bitcast, yi, f32t);
            let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
            // Do not let a missing sign proof mask the trap under test.
            let sat_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[abs_x]);
            let abs_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[yf]);
            let sat_y = s.op(b, "unary.f32", Attr::ReadNone, f32t, 7, &[abs_y]);
            let half = s.m.f32(0.5f32.to_bits());
            let neg_half = s.m.f32((-0.5f32).to_bits());
            let zero = s.m.f32(0);

            let out = match trap {
                // 0: FMax(x, +0.0) can preserve -0.0 under IEEE-754-2008 maxNum
                0 => {
                    let mx = s.op(b, "binary.f32", Attr::ReadNone, f32t, 35, &[xf, zero]);
                    emit_legacy_mul(&mut s, b, mx, half)
                }
                // 1: SiToFp can be negative -> (-1.0) * (+0.0) = -0.0
                1 => {
                    let si = s.m.cast(b, Cast::SiToFp, xi, f32t);
                    emit_legacy_mul(&mut s, b, si, sat_y)
                }
                // 2: negative constant factor (-0.5) * (+0.0) = -0.0
                2 => emit_legacy_mul(&mut s, b, sat_x, neg_half),
                // 3: dynamic value capped by a positive subnormal can be +0.0/subnormal -> (+0.0) * (+Inf) = NaN
                3 => {
                    let sub = s.m.f32(0x0000_0001);
                    let small = s.op(b, "binary.f32", Attr::ReadNone, f32t, 36, &[sat_y, sub]);
                    emit_legacy_mul(&mut s, b, abs_x, small)
                }
                // 4: Sqrt(unknown) can return -0.0 for x = -0.0
                4 => {
                    let sq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 24, &[xf]);
                    emit_legacy_mul(&mut s, b, sq, half)
                }
                // 5: Rsqrt(unknown) can return -Inf for x = -0.0
                5 => {
                    let rsq = s.op(b, "unary.f32", Attr::ReadNone, f32t, 25, &[xf]);
                    emit_legacy_mul(&mut s, b, rsq, half)
                }
                // 6: Exp(unknown) can be +Inf -> (+Inf) * (+0.0) = NaN
                6 => {
                    let ex = s.op(b, "unary.f32", Attr::ReadNone, f32t, 21, &[xf]);
                    emit_legacy_mul(&mut s, b, ex, sat_y)
                }
                // 7: FDiv by tiny normal constant (1e-35) can overflow UiToFp to +Inf
                7 => {
                    let ui = s.m.cast(b, Cast::UiToFp, xi, f32t);
                    let tiny = s.m.f32(1e-35f32.to_bits());
                    let q = s.m.bin(b, Bin::SDiv, ui, tiny);
                    emit_legacy_mul(&mut s, b, q, sat_y)
                }
                // 8: FDiv sat_x / f32::MIN_POSITIVE hits bound 0 - (-126) = 126 (must stay unbounded)
                8 => {
                    let min_pos = s.m.f32(f32::MIN_POSITIVE.to_bits());
                    let q = s.m.bin(b, Bin::SDiv, sat_x, min_pos);
                    emit_legacy_mul(&mut s, b, q, sat_y)
                }
                // 9: FAbs(x) * saturate(abs(y)): FAbs(x) can be +Inf, and +Inf * +0.0 = NaN
                9 => emit_legacy_mul(&mut s, b, abs_x, sat_y),
                // 10: arbitrary unknown floats
                10 => emit_legacy_mul(&mut s, b, xf, yf),
                // 11: Round(unknown) can return -0.0 for x = -0.1
                11 => {
                    let rn = s.op(b, "unary.f32", Attr::ReadNone, f32t, 26, &[xf]);
                    emit_legacy_mul(&mut s, b, rn, half)
                }
                // 12: Frc(unknown) can be NaN for x = ±Inf
                _ => {
                    let fr = s.op(b, "unary.f32", Attr::ReadNone, f32t, 22, &[xf]);
                    emit_legacy_mul(&mut s, b, fr, sat_y)
                }
            };
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            count_selects(&s.m)
        };

        for trap in 0..=12u8 {
            assert_eq!(run_trap(trap), 1, "unsafe trap {trap} MUST NOT fold");
        }

        // Direct two-factor check: positive subnormal constant is NOT treated as
        // `is_pos_normal_f32_const`, so `mleg(FAbs(x), +min_subnormal)` must not fold.
        let mut s = Shader::new(false);
        let b = s.entry;
        let f32t = s.t.f32;
        let (xi, _) = load_two_u32s(&mut s, b);
        let xf = s.m.cast(b, Cast::Bitcast, xi, f32t);
        let abs_x = s.op(b, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
        let sub = s.m.f32(0x0000_0001);
        assert!(!s.m.legacy_product_is_exact(abs_x, sub, None));

        // `FMin(FAbs(a), FAbs(b)) == 0.0` guard must NOT fold even for non-negative
        // finite factors (DXIL allows FMin to flush subnormals such as 0x0000_0001
        // while fmul(0x0000_0001, f32::MAX) may stay non-zero).
        let mut s_fmin = Shader::new(false);
        let bf = s_fmin.entry;
        let f32t = s_fmin.t.f32;
        let (xi, yi) = load_two_u32s(&mut s_fmin, bf);
        let xf = s_fmin.m.cast(bf, Cast::Bitcast, xi, f32t);
        let yf = s_fmin.m.cast(bf, Cast::Bitcast, yi, f32t);
        let abs_x = s_fmin.op(bf, "unary.f32", Attr::ReadNone, f32t, 6, &[xf]);
        let abs_y = s_fmin.op(bf, "unary.f32", Attr::ReadNone, f32t, 6, &[yf]);
        let sat_x = s_fmin.op(bf, "unary.f32", Attr::ReadNone, f32t, 7, &[abs_x]);
        let sat_y = s_fmin.op(bf, "unary.f32", Attr::ReadNone, f32t, 7, &[abs_y]);
        let out_fmin = emit_legacy_mul_fmin(&mut s_fmin, bf, sat_x, sat_y);
        sink_f32(&mut s_fmin, bf, out_fmin);
        let min_sub = s_fmin.m.f32(0x0000_0001);
        let fmax = s_fmin.m.f32(f32::MAX.to_bits());
        let out_sub = emit_legacy_mul_fmin(&mut s_fmin, bf, min_sub, fmax);
        sink_f32(&mut s_fmin, bf, out_sub);
        s_fmin.m.terminate(bf, Term::Ret);
        s_fmin.m.optimise(FOLD | DEAD);
        assert_eq!(
            count_selects(&s_fmin.m),
            2,
            "FMin(FAbs(a), FAbs(b)) == 0 guard must keep select (including 0x0000_0001 * f32::MAX)"
        );
    }

    #[test]
    fn legacy_fdiv_bounds_straddle_powers_of_two() {
        let mut s = Shader::new(false);
        let one = s.m.f32(1.0_f32.to_bits());
        for exp in [-20, -1, 0, 1, 4, 23, 60] {
            let power = 2.0_f32.powi(exp).to_bits();
            for (bits, top, inverse) in [
                (power - 1, exp, 1 - exp),
                (power, exp, -exp),
                (power + 1, exp + 1, -exp),
            ] {
                let k = s.m.f32(bits);
                let quotient = s.m.bin(s.entry, Bin::SDiv, one, k);
                assert_eq!(s.m.float_nonneg_info(k).bound, Some(top as f32), "{bits:#x}");
                assert_eq!(s.m.float_nonneg_info(quotient).bound, Some(inverse as f32), "1 / {bits:#x}");
            }
        }
    }

    #[test]
    fn legacy_fdiv_keeps_signed_overflow_and_underflow_guards() {
        for d in [-255.0_f32, 0.0, -0.0, f32::MIN_POSITIVE, f32::MAX, f32::INFINITY, f32::NAN] {
            let mut s = Shader::new(false);
            let b = s.entry;
            let (x, y) = load_two_u32s(&mut s, b);
            let x = s.m.cast(b, Cast::UiToFp, x, s.t.f32);
            let y = s.m.cast(b, Cast::UiToFp, y, s.t.f32);
            let k = s.m.f32(d.to_bits());
            let q = s.m.bin(b, Bin::SDiv, x, k);
            let out = emit_legacy_mul(&mut s, b, q, y);
            sink_f32(&mut s, b, out);
            s.m.terminate(b, Term::Ret);
            s.m.optimise(FOLD | DEAD);
            assert_eq!(count_selects(&s.m), 1, "guard lost for divisor {d:?}");
        }
    }
}
