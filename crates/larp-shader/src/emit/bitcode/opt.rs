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
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::hash::{Hash, Hasher};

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
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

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
            h.add(2);
            h.add(u64::from(*p));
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
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => p1 == p2 && x1 == x2 && y1 == y2,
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
    /// Immediate dominator of each reached block (`usize::MAX` if unreachable).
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
        _ => pred::SGE,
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

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let mut effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | DEAD) != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            let effects = effects.as_mut().expect("effects computed");
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..8 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    changed |= self.factor_select_i1();
                }
                if passes & REUSE != 0 {
                    changed |= self.eliminate_uniform_wave_read_first(effects);
                }
                changed |= self.merge(passes, effects);
                if passes & REUSE != 0 {
                    changed |= self.licm(passes, effects);
                }
                if passes & (FIXED | REUSE) == (FIXED | REUSE) {
                    changed |= self.hoist_host_tables(effects);
                }
                if passes & LOADS != 0 {
                    changed |= self.hoist_base_chain_umin();
                    changed |= self.coalesce_raw_loads(effects);
                }
                let mut reached = None;
                if passes & FOLD != 0 {
                    changed |= self.rewrite_int_fabs(effects);
                    changed |= self.retype_float_phis();
                    let pruned = self.prune();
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
                    }
                    if self.simplify_legacy_mul() {
                        changed = true;
                        dead_clean = false;
                        reached = None;
                    }
                    if self.fuse_fmad(effects) {
                        changed = true;
                        dead_clean = false;
                        reached = None;
                    }
                    let simplified = self.simplify_cfg(reached)
                        || self.merge_same_cond_diamonds(effects);
                    if simplified {
                        dead_clean = false;
                    }
                    changed |= simplified;
                } else if changed {
                    dead_clean = false;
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
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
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
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                // If exactly one arm is a constant equal to `!holds`, the select
                // can evaluate to `holds` only by taking the other arm.
                let is_bool_k = |val: V, expected: bool| {
                    self.int_k(val) == Some((1, u64::from(expected)))
                };
                match (is_bool_k(t, !holds), is_bool_k(f, !holds)) {
                    (true, false) => {
                        self.learn(c, false, facts, depth - 1);
                        self.learn(f, holds, facts, depth - 1);
                    }
                    (false, true) => {
                        self.learn(c, true, facts, depth - 1);
                        self.learn(t, holds, facts, depth - 1);
                    }
                    (false, false) => {
                        if t == f {
                            self.learn(t, holds, facts, depth - 1);
                        } else if !holds && t == c {
                            self.learn(c, false, facts, depth - 1);
                            self.learn(f, false, facts, depth - 1);
                        } else if holds && f == c {
                            self.learn(c, true, facts, depth - 1);
                            self.learn(t, true, facts, depth - 1);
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
                                    [Some(v), Some(x), Some(y)]
                                } else {
                                    [Some(v), None, None]
                                }
                            };
                            let ts = implied(t);
                            let fs = implied(f);
                            for tv in ts.into_iter().flatten() {
                                if fs.contains(&Some(tv)) {
                                    self.learn(tv, holds, facts, depth - 1);
                                }
                            }
                        }
                    }
                    (true, true) => {}
                }
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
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
        let to_float = matches!(to_ty, TypeDef::Float);
        match self.consts.get(c as usize).map(|(_, k)| k) {
            Some(Const::Int(bits)) if to_float && self.int_bits(from) == Some(32) => {
                let b32 = *bits as u32;
                !((b32 & 0x7fc0_0000) == 0x7f80_0000 && (b32 & 0x003f_ffff) != 0)
            }
            Some(Const::Float(_)) if self.int_bits(to) == Some(32) => true,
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
                // Float `double_fneg`: `fsub(-0.0, fsub(-0.0, x)) -> x` and
                // `fsub(-0.0, const_f) -> -const_f` (exact IEEE bit-31 flip).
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
                                let max_v = self.known_u32_max(other, 12);
                                let top_mask = if max_v == 0 {
                                    0u32
                                } else {
                                    u32::MAX >> max_v.leading_zeros()
                                };
                                if ((k_outer as u32) & top_mask) == top_mask {
                                    return Some(other);
                                }
                            }
                            if let V::Inst(j) = other
                                && let Op::Bin(Bin::And, x, y) = self.insts[j as usize].op
                            {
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
                        // `lshr(shl(y, s), s) -> y` (if top `s` bits are 0) else `and(y, (1<<(bits-s))-1)`.
                        if let Some(s) = kb
                            && s > 0
                            && s < u64::from(bits)
                            && let V::Inst(j) = a
                            && let Op::Bin(Bin::Shl, y, ks2) = self.insts[j as usize].op
                            && self.int_k(ks2).is_some_and(|(_, s2)| s2 == s)
                        {
                            let keep_mask = (1u64 << (u64::from(bits) - s)) - 1;
                            if bits == 32 && u64::from(self.known_u32_max(y, 12)) <= keep_mask {
                                return Some(y);
                            }
                            let km = self.k(ty, bits, keep_mask);
                            self.insts[i as usize].op = Op::Bin(Bin::And, y, km);
                            *changed = true;
                        }
                        None
                    }
                    Bin::Shl => {
                        // `shl(lshr(x, s), s) -> and(x, !((1<<s)-1))` and
                        // `shl(and(lshr(x, s), m), s) -> and(x, (m << s) & all)`.
                        if let Some(s) = kb
                            && s > 0
                            && s < u64::from(bits)
                            && let V::Inst(j) = a
                        {
                            match self.insts[j as usize].op {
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
                    && let (Const::Float(x), Const::Float(y)) =
                        (&self.consts[x as usize].1, &self.consts[y as usize].1)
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
                        let nz_a = self.is_provably_nonzero_finite_f32(ma);
                        let nz_b = self.is_provably_nonzero_finite_f32(mb);
                        if self.is_provably_nonzero_finite_f32(z_arg) {
                            return Some(f);
                        }
                        let nn_a = self.is_provably_nonneg_f32(ma, 8);
                        let nn_b = self.is_provably_nonneg_f32(mb, 8);
                        if (nn_a
                            && nn_b
                            && self.is_provably_finite_f32(ma, 8)
                            && self.is_provably_finite_f32(mb, 8))
                            || (nz_a && nn_a && nn_b)
                            || (nz_b && nn_b && nn_a)
                        {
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
                        let nn_a = self.is_provably_nonneg_f32(ma, 8);
                        let nn_b = self.is_provably_nonneg_f32(mb, 8);
                        if (nz_a && nz_b)
                            || (nz_a && nn_a && nn_b)
                            || (nz_b && nn_b && nn_a)
                            || (nn_a
                                && nn_b
                                && self.is_provably_finite_f32(ma, 8)
                                && self.is_provably_finite_f32(mb, 8))
                        {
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
                    _ => None,
                }
            }
            Op::Call(f, ref args) => {
                // Constant-fold `unary.i32(Bfrev=30, k)`, `unaryBits.i32(Countbits=31/FirstbitLo=32, k)`,
                // and constant lane/quad broadcasts (`quadOp`, `quadReadLaneAt`, `waveReadLaneFirst`,
                // `waveReadLaneAt`).
                let fname = self.funcs[f as usize].name.as_str();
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

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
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

    /// Whether any block other than `skip_block` calls `dx.op.discard` or a
    /// UAV store / atomic (`bufferStore`, `rawBufferStore`, `textureStore`,
    /// `atomic*`).
    pub(crate) fn has_discard_or_uav_write(&self, skip_block: usize) -> bool {
        let interesting: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name == "discard"
                    || name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("textureStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !interesting.iter().any(|&x| x) {
            return false;
        }
        self.blocks
            .iter()
            .enumerate()
            .filter(|&(b, _)| b != skip_block)
            .flat_map(|(_, blk)| &blk.body)
            .any(|&i| {
                matches!(self.insts[i as usize].op, Op::Call(f, _) if interesting[f as usize])
            })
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
        if !raw_buf_load_fn[*f as usize] || args.len() != 6 {
            return None;
        }
        if self.int_k(args[0]) != Some((32, 139)) {
            return None;
        }
        let (_, m) = self.int_k(args[4])?;
        let m = m as u8;
        if m == 0 || m > 15 {
            return None;
        }
        Some(((*f, args[1], args[2], args[3]), m))
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, effects: &[Effect]) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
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
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, raw_mark, bits_mark, cmp_mark, discard_mark) => {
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
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 32);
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
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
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
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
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
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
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
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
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
    fn licm(&mut self, passes: u32, effects: &[Effect]) -> bool {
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
                if !guaranteed {
                    continue;
                }

                let mut block_had_hoist = false;
                for &id in &self.blocks[b].body {
                    if let Some(df) = discard_fn
                        && matches!(self.insts[id as usize].op, Op::Call(f, _) if f == df)
                    {
                        break;
                    }
                    if !live[id as usize] {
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
    /// `t253` `SLOT_SHIFTS`, `t255` `SLOT_STRIDES`), their address/decode
    /// chains (`in_heap`, `packed_shift`, `UMin`), duplicate heap/binding
    /// handles (`createHandleFromHeap`, `annotateHandle`), and pre-discard
    /// `isHelperLane.i1()` calls across sibling blocks to their lowest common
    /// dominator (LCA), and hoists loop-invariant table/handle chains out of
    /// natural loops to the loop header's immediate dominator.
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
                    } else if Some(*f) == ff.binding
                        || Some(*f) == heap_fn
                        || Some(*f) == ff.annotate
                    {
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
                    || matches!(
                        self.insts[id].op,
                        Op::Call(f, _) if Some(f) == ff.binding || Some(f) == heap_fn
                    );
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

        let mut eligible = vec![false; n_insts];
        for id in 0..n_insts {
            eligible[id] = is_host_table_load[id]
                || is_handle_op[id]
                || is_pre_discard_helper[id]
                || table_val[id]
                || feeds[id];
        }

        // Approximate RPO instruction offset per block so non-loop Phase A LCA
        // hoisting can cap live-range expansion of cheap standalone decode ALU
        // and `annotateHandle` instructions.
        let mut block_rpo_start = vec![0usize; n_blocks];
        {
            let mut acc = 0usize;
            for &b in &tree.order {
                block_rpo_start[b] = acc;
                acc += self.blocks[b].phis.len() + self.blocks[b].body.len();
            }
        }

        let mut any_changed = false;

        // Phase A: Hoist structurally identical eligible instructions across sibling blocks
        // to their lowest common dominator (LCA), iterating so address -> load -> extract ->
        // in_heap -> UMin -> createHandleFromHeap -> annotateHandle all hoist together.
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
                // Cap non-loop LCA hoisting span for standalone cheap decode ALU
                // and `annotateHandle` so live ranges do not stretch across huge
                // shaders (HostTable loads, handle creation, pre-discard helpers,
                // and their address feeders stay unbounded).
                if !feeds_primary[rep as usize] {
                    let lca_pos = block_rpo_start[lca];
                    let lca_depth = tree.depth[lca];
                    let max_dist = group
                        .iter()
                        .map(|&id| block_rpo_start[inst_block[id as usize]].saturating_sub(lca_pos))
                        .max()
                        .unwrap_or(0);
                    let max_drop = group
                        .iter()
                        .map(|&id| tree.depth[inst_block[id as usize]].saturating_sub(lca_depth))
                        .max()
                        .unwrap_or(0);
                    if max_dist > 512 && !(group.len() >= 3 && max_drop <= 4) {
                        continue;
                    }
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

        // Phase B: Hoist loop-invariant HostTable loads, address/decode chains,
        // handles, and pre-discard `isHelperLane` calls out of natural loops to
        // `idom[loop_header]`.
        let mut loop_headers: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut any_loop = false;
        let mut in_nat = vec![false; n_blocks];
        let mut lstack: Vec<usize> = Vec::new();
        for &u in &tree.order {
            for &h in successors(self.blocks[u].term).iter() {
                if h == 0 || tree.idom[h] == h || !tree.dominates(h, u) {
                    continue;
                }
                in_nat.fill(false);
                in_nat[h] = true;
                if !loop_headers[h].contains(&h) {
                    loop_headers[h].push(h);
                    any_loop = true;
                }
                if !in_nat[u] {
                    in_nat[u] = true;
                    lstack.push(u);
                }
                while let Some(cur) = lstack.pop() {
                    if !loop_headers[cur].contains(&h) {
                        loop_headers[cur].push(h);
                        any_loop = true;
                    }
                    for &p in &tree.preds[cur] {
                        if !in_nat[p] {
                            in_nat[p] = true;
                            lstack.push(p);
                        }
                    }
                }
            }
        }

        if any_loop {
            for hs in &mut loop_headers {
                if hs.len() > 1 {
                    hs.sort_unstable_by_key(|&h| tree.depth[h]);
                }
            }
            for &b in &tree.order {
                if loop_headers[b].is_empty() {
                    continue;
                }
                let body = std::mem::take(&mut self.blocks[b].body);
                let mut kept = Vec::with_capacity(body.len());
                for id in body {
                    if eligible[id as usize] {
                        let mut target_blk = None;
                        for &h in &loop_headers[b] {
                            let target = tree.idom[h];
                            if target == usize::MAX || target == b {
                                continue;
                            }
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
                                target_blk = Some(target);
                                break;
                            }
                        }
                        if let Some(target) = target_blk {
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

    /// Upgrades `align` on provably 8B/16B-aligned `dx.op.rawBufferLoad.*` and
    /// `dx.op.rawBufferStore.*` (`elementOffset == undef`) so host compilers
    /// emit single wide `LDG.E.128`/`LDG.E.64` instead of split 32-bit loads.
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
                let (align_idx, off, cur_align) = if is_raw_load[*f as usize]
                    && args.len() == 6
                    && self.int_k(args[0]) == Some((32, 139))
                    && self.is_undef(args[3])
                {
                    let cur = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                    (5usize, args[2], cur)
                } else if is_raw_store[*f as usize]
                    && args.len() == 10
                    && self.int_k(args[0]) == Some((32, 140))
                    && self.is_undef(args[3])
                {
                    let cur = self.int_k(args[9]).map_or(4, |(_, a)| a as u32);
                    (9usize, args[2], cur)
                } else {
                    continue;
                };
                if cur_align >= 16 {
                    continue;
                }
                let prov = self.known_align(off, 12);
                let new_align = if prov >= 16 {
                    16
                } else if prov >= 8 {
                    8
                } else {
                    4
                };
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
        let has_inner_offset = |u: V| -> bool {
            let V::Inst(ui) = u else { return false };
            match self.insts[ui as usize].op {
                Op::Bin(Bin::Add, a, b) => self.int_k(a).is_some() || self.int_k(b).is_some(),
                Op::Bin(Bin::Or, a, b) => {
                    self.int_k(b).is_some_and(|(_, k)| (k as u32) < self.known_align(a, 12))
                        || self.int_k(a).is_some_and(|(_, k)| (k as u32) < self.known_align(b, 12))
                }
                Op::Select(..) => true,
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
                && (has_inner_offset(off_v) || self.known_u32_max(off_v, 12) <= g)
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
                            if k32 < self.known_align(a, 12) {
                                d = d.wrapping_add(k32);
                                u = a;
                                continue;
                            }
                        } else if let Some((32, k)) = self.int_k(a) {
                            let k32 = k as u32;
                            if k32 < self.known_align(b, 12) {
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
                let (base, cap, shift) = key;
                let max_delta = entries.iter().map(|&(_, _, d)| d).max().unwrap_or(0);
                if max_delta == 0 || max_delta > 48 {
                    continue;
                }
                let align = self.known_align(base, 12);
                if max_delta >= align {
                    continue;
                }
                if let Some(sv) = shift
                    && self.known_align(sv, 12) < align
                {
                    continue;
                }
                let first_id = entries[0].1;
                let umin_id = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty: i32t,
                    op: Op::Call(umin_fn, vec![op40, base, cap]),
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
    /// `groupId`, uniform CBV/read-only-SRV loads, uniform `waveReadLaneFirst`
    /// results, uniform pure ALU, and PHIs on non-divergent entries).
    fn eliminate_uniform_wave_read_first(&mut self, effects: &[Effect]) -> bool {
        let is_wrlf: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.waveReadLaneFirst."))
            .collect();
        if !is_wrlf.iter().any(|&x| x) || self.blocks.is_empty() {
            return false;
        }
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

        let mut uniform_val = vec![false; n_insts];
        let mut divergent_blk = vec![false; n_blocks];
        let is_val_unif = |uv: &[bool], v: V| -> bool {
            match v {
                V::Const(c) => !matches!(self.consts[c as usize].1, Const::Undef),
                V::Inst(id) => uv[id as usize],
                V::Global(_) | V::Func(_) => true,
            }
        };

        for _round in 0..4 {
            divergent_blk.fill(false);
            let mut dq = std::collections::VecDeque::new();
            for &b in &tree.order {
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term
                    && t != f
                    && !is_val_unif(&uniform_val, c)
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
                        if uniform_val[p as usize] {
                            continue;
                        }
                        if let Op::Phi(inc) = &self.insts[p as usize].op
                            && !inc.is_empty()
                            && inc.iter().all(|&(v, _)| is_val_unif(&uniform_val, v))
                        {
                            uniform_val[p as usize] = true;
                            progress = true;
                        }
                    }
                }
                let mut seen_buf_write = false;
                for &id in &self.blocks[b].body {
                    if any_buf_store
                        && matches!(self.insts[id as usize].op, Op::Call(f, _) if is_buf_write[f as usize])
                    {
                        seen_buf_write = true;
                    }
                    if uniform_val[id as usize] {
                        continue;
                    }
                    let u = match &self.insts[id as usize].op {
                        Op::Bin(_, a, bb) | Op::Cmp(_, a, bb) => {
                            is_val_unif(&uniform_val, *a) && is_val_unif(&uniform_val, *bb)
                        }
                        Op::Cast(_, x) | Op::Extract(x, _) => is_val_unif(&uniform_val, *x),
                        Op::Select(c, t, f) => {
                            is_val_unif(&uniform_val, *c)
                                && is_val_unif(&uniform_val, *t)
                                && is_val_unif(&uniform_val, *f)
                        }
                        Op::Gep(_, base, idxs) => {
                            is_val_unif(&uniform_val, *base)
                                && idxs.iter().all(|&idx| is_val_unif(&uniform_val, idx))
                        }
                        Op::Load(p) => {
                            let base = match *p {
                                V::Inst(g) => match &self.insts[g as usize].op {
                                    Op::Gep(_, base, _) => *base,
                                    _ => *p,
                                },
                                _ => *p,
                            };
                            matches!(base, V::Global(g) if self.globals[g as usize].init.is_some())
                                && is_val_unif(&uniform_val, *p)
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let short = name.strip_prefix("dx.op.").unwrap_or(name);
                            let all_args_unif = || args.iter().all(|&a| is_val_unif(&uniform_val, a));
                            if short == "groupId.i32"
                                || short.starts_with("waveReadLaneFirst.")
                                || short.starts_with("waveActive")
                            {
                                true
                            } else if short.starts_with("waveReadLaneAt.") {
                                args.get(2).is_some_and(|&lane| is_val_unif(&uniform_val, lane))
                            } else if short == "createHandleFromHeap"
                                || short == "createHandleFromBinding"
                            {
                                args.get(3).and_then(|&v| self.int_k(v)) == Some((1, 0))
                                    && all_args_unif()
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
                                all_args_unif()
                            } else if short.starts_with("unary.") {
                                !matches!(
                                    args.first().and_then(|&v| self.int_k(v)),
                                    Some((_, 83..=86))
                                ) && all_args_unif()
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
                                srv_ok
                                    && args.iter().enumerate().all(|(idx, &a)| {
                                        (idx >= 3 && self.is_undef(a))
                                            || is_val_unif(&uniform_val, a)
                                    })
                            } else {
                                let _ = effects;
                                false
                            }
                        }
                        _ => false,
                    };
                    if u {
                        uniform_val[id as usize] = true;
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
            for &id in &self.blocks[b].body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && is_wrlf[*f as usize]
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 118))
                {
                    let val = args[1];
                    if is_val_unif(&uniform_val, val)
                        && self.type_of(val) == self.insts[id as usize].ty
                    {
                        repl[id as usize] = Some(val);
                        changed = true;
                    }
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
        let unary_f32_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.unary.f32")
            .map(|i| i as u32);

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
                    if let Some(uf) = unary_f32_fn
                        && let Op::Call(f, args) = &self.insts[id as usize].op
                        && *f == uf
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

    /// Guarded same-BB post-clamp coalescing of adjacent scalar
    /// `rawBufferLoad.i32(mask=1)` calls on provably non-straddling handles
    /// into 2/3/4-dword vector loads (`mask = 3/7/15`) with true alignment.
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
        let mut has_extract0 = vec![false; n_insts];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), 0) => has_extract0[*src as usize] = true,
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
            guard: Option<u32>,
            scaled_t252: bool,
            orig_align: u32,
            kind: CoalesceHandle,
        }

        let reached = self.reached();
        let mut widened: Vec<(u32, u8, u32)> = Vec::new();
        let mut rewrites: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        let mut seg: Vec<Cand> = Vec::new();
        let mut raw_srv_seg: Vec<Cand> = Vec::new();
        let mut host_seg: Vec<Cand> = Vec::new();

        let flush_seg = |m: &Self,
                         seg: &mut Vec<Cand>,
                         max_dist: usize,
                         widened: &mut Vec<(u32, u8, u32)>,
                         rewrites: &mut [Option<(u32, u32)>]| {
            if seg.len() < 2 {
                seg.clear();
                return;
            }
            let mut consumed = vec![false; seg.len()];
            for i in 0..seg.len() {
                if consumed[i] {
                    continue;
                }
                let c0 = seg[i];
                if m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                if c0.kind == CoalesceHandle::AlignedGranule16
                    && (c0.scaled_t252
                        || c0.base.is_some_and(|b| m.known_align(b, 12) < 16)
                        || c0.shift.is_some_and(|s| m.known_align(s, 12) < 16))
                {
                    continue;
                }
                let max_base = c0.base.map_or(0u64, |b| u64::from(m.known_u32_max(b, 12)));
                let max_shift = c0.shift.map_or(0u64, |s| u64::from(m.known_u32_max(s, 12)));
                let mut lanes: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut n = 1usize;
                for k in 1..4usize {
                    if c0.kind == CoalesceHandle::AlignedGranule16
                        && (c0.delta % 16) + 4 * (k as u32 + 1) > 16
                    {
                        break;
                    }
                    let Some(want_delta) = c0.delta.checked_add(4 * (k as u32)) else {
                        break;
                    };
                    // Soundness guard when unwrapping `shifted` or `UMin`:
                    // verify no lane in `0..=k` can wrap `u32` or clamp at `guard`.
                    if c0.shift.is_some() || c0.guard.is_some() {
                        let max_end = max_base + u64::from(want_delta) + max_shift;
                        if max_end > u64::from(u32::MAX) {
                            break;
                        }
                        if let Some(g) = c0.guard
                            && max_end > u64::from(g)
                        {
                            break;
                        }
                    }
                    let mut found = false;
                    for j in (i + 1)..seg.len() {
                        if seg[j].pos - c0.pos > max_dist {
                            break;
                        }
                        if !consumed[j]
                            && seg[j].handle == c0.handle
                            && seg[j].elem_off == c0.elem_off
                            && seg[j].base == c0.base
                            && seg[j].shift == c0.shift
                            && seg[j].guard == c0.guard
                            && seg[j].scaled_t252 == c0.scaled_t252
                            && seg[j].delta == want_delta
                        {
                            lanes[k - 1].push(j);
                            found = true;
                        }
                    }
                    if !found {
                        break;
                    }
                    n = k + 1;
                }
                if n >= 2 {
                    consumed[i] = true;
                    for k in 1..n {
                        for &j in &lanes[k - 1] {
                            consumed[j] = true;
                            rewrites[seg[j].id as usize] = Some((c0.id, k as u32));
                        }
                    }
                    let new_mask = (1u8 << n) - 1;
                    let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                    let new_align = if prov_align >= 16 {
                        16
                    } else if prov_align >= 8 {
                        8
                    } else {
                        4
                    };
                    widened.push((c0.id, new_mask, new_align));
                }
            }
            seg.clear();
        };

        // Out-of-order coalescer shared by `HostTable` (`t252`/`t253`/`t255`, survives
        // shader writes, `HOST_TABLE_COALESCE_MAX_DIST`) and `RawSrv` (generic heap/root
        // raw SRVs, flushed on every `Effect::Writes`, `RAW_SRV_COALESCE_MAX_DIST`).
        // Moves the lowest-offset load (and its pure offset chain if needed) ahead of
        // the earliest matched load to preserve SSA dominance.
        let mut block_moves: Vec<(usize, Vec<(usize, Vec<u32>)>, Vec<u32>)> = Vec::new();
        let flush_ooo_seg = |m: &Self,
                             blk_idx: usize,
                             blk_body: &[u32],
                             ooo_seg: &mut Vec<Cand>,
                             max_dist: usize,
                             allow_two_gap: bool,
                             widened: &mut Vec<(u32, u8, u32)>,
                             rewrites: &mut [Option<(u32, u32)>],
                             block_moves: &mut Vec<(usize, Vec<(usize, Vec<u32>)>, Vec<u32>)>| {
            if ooo_seg.len() < 2 {
                ooo_seg.clear();
                return;
            }
            let mut pos_in_blk: FxHashMap<u32, usize> = FxHashMap::default();
            for (p, &id) in blk_body.iter().enumerate() {
                pos_in_blk.insert(id, p);
            }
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
            let mut moved_set: Vec<u32> = Vec::new();
            let mut insertions: Vec<(usize, Vec<u32>)> = Vec::new();

            for &i in &order {
                if consumed[i] {
                    continue;
                }
                let c0 = ooo_seg[i];
                if m.known_u32_max(c0.off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                let max_base = c0.base.map_or(0u64, |b| u64::from(m.known_u32_max(b, 12)));
                let max_shift = c0.shift.map_or(0u64, |s| u64::from(m.known_u32_max(s, 12)));

                // Collect candidate partners within `[c0.delta, c0.delta + 12]` on the same base.
                let mut members: Vec<(usize, u32)> = Vec::new(); // (seg_idx, lane)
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
                    let diff = cj.delta - c0.delta;
                    if diff > 12 || diff % 4 != 0 {
                        continue;
                    }
                    let lane = diff / 4;
                    if c0.shift.is_some() || c0.guard.is_some() {
                        let max_end = max_base + u64::from(cj.delta) + max_shift;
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
                            &pos_in_blk,
                            &moved_set,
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
                let max_lane = members.iter().map(|&(_, l)| l).max().unwrap_or(0);
                if max_lane == 0 {
                    continue;
                }
                // For generic `RawSrv`, avoid widening a sparse 2-load `{0, 3}` pair
                // across 2 unused intermediate dwords.
                if !allow_two_gap && max_lane == 3 && !members.iter().any(|&(_, l)| l == 1 || l == 2) {
                    continue;
                }
                // Schedule moving `c0` (and its pure offset chain if after `earliest_pos`)
                // right before `earliest_pos` so SSA dominance holds for all lanes.
                if c0.pos > earliest_pos {
                    let mut to_ins = Vec::with_capacity(4);
                    let ok = collect_pure_offset_prefix(
                        m,
                        c0.off,
                        earliest_pos,
                        &pos_in_blk,
                        &moved_set,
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
                }
                let new_mask = (1u8 << (max_lane + 1)) - 1;
                let prov_align = m.known_align(c0.off, 12).max(c0.orig_align);
                let new_align = if prov_align >= 16 {
                    16
                } else if prov_align >= 8 {
                    8
                } else {
                    4
                };
                widened.push((c0.id, new_mask, new_align));
            }
            if !insertions.is_empty() {
                block_moves.push((blk_idx, insertions, moved_set));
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
            for (pos, &id) in blk.body.iter().enumerate() {
                if self.class(effects, id) == Effect::Writes {
                    // Host tables (`t252`/`t253`/`t255`) are host-immutable, so shader
                    // writes/barriers only flush `AlignedGranule16` (`seg`) and `RawSrv` (`raw_srv_seg`).
                    flush_seg(self, &mut seg, COALESCE_MAX_DIST, &mut widened, &mut rewrites);
                    flush_ooo_seg(
                        self,
                        b,
                        &blk.body,
                        &mut raw_srv_seg,
                        RAW_SRV_COALESCE_MAX_DIST,
                        false,
                        &mut widened,
                        &mut rewrites,
                        &mut block_moves,
                    );
                    continue;
                }
                if unsafe_coalesce[id as usize] || !has_extract0[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if *f != raw_load_i32_fn
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                    || self.int_k(args[4]) != Some((8, 1))
                {
                    continue;
                }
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
                    guard,
                    scaled_t252,
                    orig_align,
                    kind,
                };
                match kind {
                    CoalesceHandle::HostTable => host_seg.push(cand),
                    CoalesceHandle::RawSrv => raw_srv_seg.push(cand),
                    CoalesceHandle::AlignedGranule16 => seg.push(cand),
                }
            }
            flush_seg(self, &mut seg, COALESCE_MAX_DIST, &mut widened, &mut rewrites);
            flush_ooo_seg(
                self,
                b,
                &blk.body,
                &mut raw_srv_seg,
                RAW_SRV_COALESCE_MAX_DIST,
                false,
                &mut widened,
                &mut rewrites,
                &mut block_moves,
            );
            flush_ooo_seg(
                self,
                b,
                &blk.body,
                &mut host_seg,
                HOST_TABLE_COALESCE_MAX_DIST,
                true,
                &mut widened,
                &mut rewrites,
                &mut block_moves,
            );
        }

        if widened.is_empty() {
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
                if let Op::Extract(V::Inst(src), 0) = insts[u as usize].op
                    && let Some((target, lane)) = rewrites[src as usize]
                {
                    insts[u as usize].op = Op::Extract(V::Inst(target), lane);
                }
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

        // S8 Layer 2 (gated on `host_float_bits() & 2 != 0`, default ON on NVIDIA):
        // forward monotone hazard taint from operations that can genuinely produce
        // `±Inf` or `NaN` from finite inputs (`fdiv`/`rcp`, `rsqrt`, `log`, `exp`,
        // `sqrt`, non-finite constants, arbitrary integer bitcasts, unknown calls).
        // Real DXIL resource loads (`rawBufferLoad`, `cbufferLoadLegacy`, `bufferLoad`,
        // `loadInput`, `sample*`, `textureLoad`, `textureGather`, `legacyF16ToF32`)
        // are treated as non-hazard so zero-sign-insensitive `v_mul_legacy_f32` matrix,
        // skinning, and lighting products fold to plain `fmul` (unlocking FFMA) while
        // every `0 * rsqrt(0)`, `0 * (1/0)`, and `0 * log2(0)` site stays guarded.
        let nv_nonhaz = crate::emit::lower::host_float_bits() & 2 != 0;
        let mut hazard = vec![false; if nv_nonhaz { n } else { 0 }];
        if nv_nonhaz {
            let is_dxil_resource_load = |name: &str| {
                name.starts_with("dx.op.rawBufferLoad.")
                    || name.starts_with("dx.op.cbufferLoadLegacy.")
                    || name.starts_with("dx.op.bufferLoad.")
                    || name.starts_with("dx.op.loadInput.")
                    || name.starts_with("dx.op.attributeAtVertex.")
                    || name.starts_with("dx.op.sample")
                    || name.starts_with("dx.op.textureLoad.")
                    || name.starts_with("dx.op.textureGather")
            };
            /// Traces `i32` / `i16` bit patterns feeding `dx.op.legacyF16ToF32` to verify
            /// whether every source lane is either a direct DXIL resource load, a finite
            /// `f16` constant, or a finite-bounded `legacyF32ToF16` / `fptrunc` (recording
            /// any float inputs into `deps` so hazard taint propagates soundly through them).
            fn collect_f16_sources(
                m: &Module,
                v: V,
                high_word: bool,
                depth: u32,
                visiting: &mut Vec<(u32, bool)>,
                deps: &mut Vec<V>,
                is_dxil_resource_load: &impl Fn(&str) -> bool,
                is_lane_move: &impl Fn(&str) -> bool,
            ) -> bool {
                if let Some((_, k)) = m.int_k(v) {
                    let h = if high_word {
                        ((k as u32) >> 16) & 0xFFFF
                    } else {
                        (k as u32) & 0xFFFF
                    };
                    return (h & 0x7C00) != 0x7C00;
                }
                if depth == 0 {
                    return false;
                }
                let V::Inst(id) = v else { return false };
                let key = (id, high_word);
                if visiting.contains(&key) {
                    return true;
                }
                let next = depth - 1;
                match &m.insts[id as usize].op {
                    Op::Extract(V::Inst(ai), _) => matches!(
                        &m.insts[*ai as usize].op,
                        Op::Call(f, _) if is_dxil_resource_load(m.funcs[*f as usize].name.as_str())
                    ),
                    Op::Bin(Bin::And, x, k) if !high_word && m.int_value(*k) == Some(0xFFFF) => {
                        collect_f16_sources(m, *x, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                    }
                    Op::Bin(Bin::And, k, x) if !high_word && m.int_value(*k) == Some(0xFFFF) => {
                        collect_f16_sources(m, *x, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                    }
                    Op::Bin(Bin::LShr, x, k) if !high_word && m.int_value(*k) == Some(16) => {
                        collect_f16_sources(m, *x, true, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                    }
                    Op::Bin(Bin::Shl, x, k) if high_word && m.int_value(*k) == Some(16) => {
                        collect_f16_sources(m, *x, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        // Packed `f16x2`: `(hi << 16) | (lo & 0xFFFF)`.
                        let is_shl16 = |val: V| -> Option<V> {
                            let V::Inst(j) = val else { return None };
                            match m.insts[j as usize].op {
                                Op::Bin(Bin::Shl, src, k) if m.int_value(k) == Some(16) => Some(src),
                                _ => None,
                            }
                        };
                        let is_low16_only = |val: V| -> bool {
                            m.known_u32_max(val, 6) <= 0xFFFF
                        };
                        if let Some(hi_src) = is_shl16(*a) && is_low16_only(*b) {
                            return if high_word {
                                collect_f16_sources(m, hi_src, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                            } else {
                                collect_f16_sources(m, *b, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                            };
                        }
                        if let Some(hi_src) = is_shl16(*b) && is_low16_only(*a) {
                            return if high_word {
                                collect_f16_sources(m, hi_src, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                            } else {
                                collect_f16_sources(m, *a, false, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                            };
                        }
                        false
                    }
                    Op::Cast(Cast::ZExt, x) if !high_word => {
                        // `zext i16 (bitcast half (loadInput.f16 / attributeAtVertex.f16) to i16) to i32`
                        // or `zext i16 (bitcast half (fptrunc float %f to half) to i16) to i32`.
                        if let V::Inst(j) = *x
                            && let Op::Cast(Cast::Bitcast, h_val) = m.insts[j as usize].op
                            && let V::Inst(k) = h_val
                        {
                            match &m.insts[k as usize].op {
                                Op::Call(f, _)
                                    if is_dxil_resource_load(m.funcs[*f as usize].name.as_str()) =>
                                {
                                    return true;
                                }
                                Op::Cast(Cast::FpTrunc, f_val)
                                    if m.types[m.type_of(*f_val).0 as usize] == TypeDef::Float =>
                                {
                                    let mut vis_lo = Vec::new();
                                    let mut vis_hi = Vec::new();
                                    let bounded = m
                                        .min_val_f32(*f_val, 6, &mut vis_lo)
                                        .is_some_and(|lo| lo >= -65504.0)
                                        && m.max_val_f32(*f_val, 6, &mut vis_hi)
                                            .is_some_and(|hi| hi <= 65504.0);
                                    if bounded {
                                        deps.push(*f_val);
                                        return true;
                                    }
                                }
                                _ => {}
                            }
                        }
                        false
                    }
                    Op::Select(_, t, f) => {
                        collect_f16_sources(m, *t, high_word, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                            && collect_f16_sources(m, *f, high_word, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                    }
                    Op::Phi(inc) if !inc.is_empty() => {
                        visiting.push(key);
                        let ok = inc.iter().all(|&(val, _)| {
                            collect_f16_sources(m, val, high_word, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                        });
                        visiting.pop();
                        ok
                    }
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if is_dxil_resource_load(name) {
                            true
                        } else if !high_word && name == "dx.op.legacyF32ToF16" && args.len() == 2 {
                            let f_val = args[1];
                            let mut vis_lo = Vec::new();
                            let mut vis_hi = Vec::new();
                            let bounded = m
                                .min_val_f32(f_val, 6, &mut vis_lo)
                                .is_some_and(|lo| lo >= -65504.0)
                                && m.max_val_f32(f_val, 6, &mut vis_hi)
                                    .is_some_and(|hi| hi <= 65504.0);
                            if bounded {
                                deps.push(f_val);
                                true
                            } else {
                                false
                            }
                        } else if is_lane_move(name) && args.len() >= 2 {
                            collect_f16_sources(m, args[1], high_word, next, visiting, deps, is_dxil_resource_load, is_lane_move)
                        } else if !high_word
                            && name == "dx.op.tertiary.i32"
                            && args.len() == 4
                            && matches!(m.int_value(args[0]), Some(51 | 52))
                            && m.int_value(args[1]) == Some(16)
                            && let Some(off @ (0 | 16)) = m.int_value(args[2])
                        {
                            collect_f16_sources(
                                m,
                                args[3],
                                off == 16,
                                next,
                                visiting,
                                deps,
                                is_dxil_resource_load,
                                is_lane_move,
                            )
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }

            /// Whether `v <= limit` on all finite non-NaN inputs (Layer 2 `nv_nonhaz`
            /// assumption), used to prove `exp2(v)` cannot overflow to `+Inf`.
            fn is_upper_bounded_on_finite(
                m: &Module,
                v: V,
                limit: f64,
                depth: u32,
                visiting: &mut Vec<u32>,
            ) -> bool {
                if let Some(k) = m.float_k(v) {
                    return k.is_finite() && f64::from(k) <= limit;
                }
                let mut max_vis = Vec::new();
                if m.max_val_f32(v, 6, &mut max_vis).is_some_and(|hi| hi <= limit) {
                    return true;
                }
                if depth == 0 {
                    return false;
                }
                let V::Inst(id) = v else { return false };
                if m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Float {
                    return false;
                }
                let next = depth - 1;
                match &m.insts[id as usize].op {
                    Op::Bin(Bin::Sub, a, b) => {
                        let mut nn_vis = Vec::new();
                        m.float_k(*a).is_some_and(|k| k.is_finite() && f64::from(k) <= limit)
                            && is_nonneg_on_finite(m, *b, next, &mut nn_vis)
                    }
                    Op::Bin(Bin::Mul, a, b) if limit >= 0.0 => {
                        let mut nn_vis = Vec::new();
                        (m.float_k(*a).is_some_and(|k| k.is_finite() && k <= 0.0)
                            && is_nonneg_on_finite(m, *b, next, &mut nn_vis))
                            || (m.float_k(*b).is_some_and(|k| k.is_finite() && k <= 0.0)
                                && is_nonneg_on_finite(m, *a, next, &mut nn_vis))
                    }
                    Op::Bin(Bin::Add, a, b) if limit >= 0.0 => {
                        is_upper_bounded_on_finite(m, *a, limit * 0.5, next, visiting)
                            && is_upper_bounded_on_finite(m, *b, limit * 0.5, next, visiting)
                    }
                    Op::Select(_, t, f) => {
                        is_upper_bounded_on_finite(m, *t, limit, next, visiting)
                            && is_upper_bounded_on_finite(m, *f, limit, next, visiting)
                    }
                    Op::Phi(inc) => {
                        if inc.is_empty() || visiting.contains(&id) {
                            return false;
                        }
                        visiting.push(id);
                        let ok = inc
                            .iter()
                            .all(|&(val, _)| is_upper_bounded_on_finite(m, val, limit, next, visiting));
                        visiting.pop();
                        ok
                    }
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if name == "dx.op.unary.f32" && args.len() == 2 {
                            match m.int_value(args[0]) {
                                Some(7 | 12 | 13 | 22) => limit >= 1.0,
                                _ => false,
                            }
                        } else if name == "dx.op.binary.f32"
                            && args.len() == 3
                            && m.int_value(args[0]) == Some(36)
                        {
                            is_upper_bounded_on_finite(m, args[1], limit, next, visiting)
                                || is_upper_bounded_on_finite(m, args[2], limit, next, visiting)
                        } else if name == "dx.op.binary.f32"
                            && args.len() == 3
                            && m.int_value(args[0]) == Some(35)
                        {
                            is_upper_bounded_on_finite(m, args[1], limit, next, visiting)
                                && is_upper_bounded_on_finite(m, args[2], limit, next, visiting)
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }

            fn strip_abs_neg(m: &Module, mut v: V) -> V {
                for _ in 0..4 {
                    let V::Inst(id) = v else { break };
                    match &m.insts[id as usize].op {
                        Op::Call(f, args)
                            if m.funcs[*f as usize].name == "dx.op.unary.f32"
                                && args.len() == 2
                                && m.int_value(args[0]) == Some(6) =>
                        {
                            v = args[1];
                        }
                        Op::Bin(Bin::Sub, a, b) if m.float_k(*a).is_some_and(|k| k == 0.0) => {
                            v = *b;
                        }
                        Op::Cast(Cast::Bitcast, inner) => {
                            if let V::Inst(j) = *inner
                                && let Op::Bin(op @ (Bin::And | Bin::Xor), a, b) =
                                    m.insts[j as usize].op
                            {
                                let mask = if op == Bin::And {
                                    0x7FFF_FFFFi64
                                } else {
                                    0x8000_0000i64
                                };
                                let src = if m.int_value(b).map(|x| x & 0xFFFF_FFFF) == Some(mask) {
                                    Some(a)
                                } else if m.int_value(a).map(|x| x & 0xFFFF_FFFF) == Some(mask) {
                                    Some(b)
                                } else {
                                    None
                                };
                                if let Some(V::Inst(k)) = src
                                    && let Op::Cast(Cast::Bitcast, f) = m.insts[k as usize].op
                                    && m.types[m.type_of(f).0 as usize] == TypeDef::Float
                                {
                                    v = f;
                                    continue;
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                v
            }

            fn same_abs(m: &Module, a: V, b: V) -> bool {
                a == b || strip_abs_neg(m, a) == strip_abs_neg(m, b)
            }

            fn is_saturate_or_sample_cmp(m: &Module, v: V) -> bool {
                let V::Inst(id) = v else { return false };
                match &m.insts[id as usize].op {
                    Op::Extract(agg, lane) if *lane < 4 && m.is_sample_cmp_call(*agg) => true,
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        (name == "dx.op.unary.f32"
                            && args.len() == 2
                            && m.int_value(args[0]) == Some(7))
                            || m.is_sample_cmp_call(v)
                    }
                    _ => false,
                }
            }

            /// Whether `v` is `>= 0.0` (including `-0.0`, for which `sqrt(-0.0) == -0.0`)
            /// on all finite non-NaN inputs (Layer 2 `nv_nonhaz` assumption).
            fn is_nonneg_on_finite(m: &Module, v: V, depth: u32, visiting: &mut Vec<u32>) -> bool {
                if let Some(k) = m.float_k(v) {
                    return !k.is_nan() && k >= 0.0;
                }
                if depth == 0 {
                    return false;
                }
                let V::Inst(id) = v else { return false };
                if m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Float {
                    return false;
                }
                let next = depth - 1;
                match &m.insts[id as usize].op {
                    Op::Cast(Cast::UiToFp, _) => true,
                    Op::Cast(Cast::Bitcast, inner) => {
                        if let V::Inst(j) = *inner {
                            match m.insts[j as usize].op {
                                Op::Cast(Cast::Bitcast, f)
                                    if m.types[m.type_of(f).0 as usize] == TypeDef::Float =>
                                {
                                    is_nonneg_on_finite(m, f, next, visiting)
                                }
                                Op::Bin(Bin::And, a, b) => {
                                    m.int_value(a).map(|x| x & 0xFFFF_FFFF) == Some(0x7FFF_FFFF)
                                        || m.int_value(b).map(|x| x & 0xFFFF_FFFF)
                                            == Some(0x7FFF_FFFF)
                                }
                                _ => false,
                            }
                        } else {
                            false
                        }
                    }
                    Op::Extract(agg, lane) if *lane < 4 && m.is_sample_cmp_call(*agg) => true,
                    Op::Bin(Bin::Mul, a, b) => {
                        same_abs(m, *a, *b)
                            || (is_nonneg_on_finite(m, *a, next, visiting)
                                && is_nonneg_on_finite(m, *b, next, visiting))
                    }
                    Op::Bin(Bin::Add, a, b) => {
                        is_nonneg_on_finite(m, *a, next, visiting)
                            && is_nonneg_on_finite(m, *b, next, visiting)
                    }
                    Op::Bin(Bin::Sub, a, b) => {
                        m.float_k(*a).is_some_and(|k| k.is_finite() && k >= 1.0)
                            && is_saturate_or_sample_cmp(m, *b)
                    }
                    Op::Select(_, t, f) => {
                        is_nonneg_on_finite(m, *t, next, visiting)
                            && is_nonneg_on_finite(m, *f, next, visiting)
                    }
                    Op::Phi(inc) => {
                        if inc.is_empty() || visiting.contains(&id) {
                            return false;
                        }
                        visiting.push(id);
                        let ok = inc
                            .iter()
                            .all(|&(val, _)| is_nonneg_on_finite(m, val, next, visiting));
                        visiting.pop();
                        ok
                    }
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if name == "dx.op.unary.f32" && args.len() == 2 {
                            matches!(m.int_value(args[0]), Some(6 | 7 | 21 | 22 | 24 | 25))
                        } else if name == "dx.op.binary.f32" && args.len() == 3 {
                            match m.int_value(args[0]) {
                                Some(35) => {
                                    is_nonneg_on_finite(m, args[1], next, visiting)
                                        || is_nonneg_on_finite(m, args[2], next, visiting)
                                }
                                Some(36) => {
                                    is_nonneg_on_finite(m, args[1], next, visiting)
                                        && is_nonneg_on_finite(m, args[2], next, visiting)
                                }
                                _ => false,
                            }
                        } else if name == "dx.op.tertiary.f32"
                            && args.len() == 4
                            && m.int_value(args[0]) == Some(46)
                        {
                            is_nonneg_on_finite(m, args[3], next, visiting)
                                && (same_abs(m, args[1], args[2])
                                    || (is_nonneg_on_finite(m, args[1], next, visiting)
                                        && is_nonneg_on_finite(m, args[2], next, visiting)))
                        } else if (name == "dx.op.dot2.f32"
                            && args.len() == 5
                            && m.int_value(args[0]) == Some(54))
                            || (name == "dx.op.dot3.f32"
                                && args.len() == 7
                                && m.int_value(args[0]) == Some(55))
                            || (name == "dx.op.dot4.f32"
                                && args.len() == 9
                                && m.int_value(args[0]) == Some(56))
                        {
                            let k = (args.len() - 1) / 2;
                            (0..k).all(|j| same_abs(m, args[1 + j], args[1 + k + j]))
                        } else if (name.starts_with("dx.op.waveReadLaneAt.")
                            || name.starts_with("dx.op.waveReadLaneFirst.")
                            || name.starts_with("dx.op.quadReadLaneAt.")
                            || name.starts_with("dx.op.quadOp."))
                            && args.len() >= 2
                        {
                            is_nonneg_on_finite(m, args[1], next, visiting)
                        } else {
                            m.is_sample_cmp_call(v)
                        }
                    }
                    _ => false,
                }
            }

            /// Whether `v` is strictly `>= 1e-30` on all finite non-NaN inputs.
            fn is_pos_nonzero_on_finite(
                m: &Module,
                v: V,
                depth: u32,
                visiting: &mut Vec<u32>,
            ) -> bool {
                if let Some(k) = m.float_k(v) {
                    return k.is_finite() && k >= 1e-30;
                }
                if depth == 0 {
                    return false;
                }
                let V::Inst(id) = v else { return false };
                if m.types[m.insts[id as usize].ty.0 as usize] != TypeDef::Float {
                    return false;
                }
                let next = depth - 1;
                match &m.insts[id as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        (is_pos_nonzero_on_finite(m, *a, next, visiting)
                            && is_nonneg_on_finite(m, *b, next, visiting))
                            || (is_pos_nonzero_on_finite(m, *b, next, visiting)
                                && is_nonneg_on_finite(m, *a, next, visiting))
                    }
                    Op::Bin(Bin::Sub, a, b) => {
                        m.float_k(*a).is_some_and(|k| k.is_finite() && k >= 1.0 + 1e-30)
                            && is_saturate_or_sample_cmp(m, *b)
                    }
                    Op::Select(_, t, f) => {
                        is_pos_nonzero_on_finite(m, *t, next, visiting)
                            && is_pos_nonzero_on_finite(m, *f, next, visiting)
                    }
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if name == "dx.op.unary.f32" && args.len() == 2 {
                            match m.int_value(args[0]) {
                                Some(24 | 25) => {
                                    // `Sqrt(x >= 1e-30) >= 1e-15`; `Rsqrt(finite x >= 1e-30) >= 5.4e-20`.
                                    is_pos_nonzero_on_finite(m, args[1], next, visiting)
                                }
                                Some(21) => {
                                    // `Exp(x >= -99) >= 2^-99 ≈ 1.5e-30`.
                                    let mut min_vis = Vec::new();
                                    m.min_val_f32(args[1], 6, &mut min_vis)
                                        .is_some_and(|lo| lo >= -99.0)
                                }
                                _ => false,
                            }
                        } else if name == "dx.op.binary.f32" && args.len() == 3 {
                            match m.int_value(args[0]) {
                                Some(35) => {
                                    is_pos_nonzero_on_finite(m, args[1], next, visiting)
                                        || is_pos_nonzero_on_finite(m, args[2], next, visiting)
                                }
                                Some(36) => {
                                    is_pos_nonzero_on_finite(m, args[1], next, visiting)
                                        && is_pos_nonzero_on_finite(m, args[2], next, visiting)
                                }
                                _ => false,
                            }
                        } else if name == "dx.op.tertiary.f32"
                            && args.len() == 4
                            && m.int_value(args[0]) == Some(46)
                        {
                            is_pos_nonzero_on_finite(m, args[3], next, visiting)
                                && (same_abs(m, args[1], args[2])
                                    || (is_nonneg_on_finite(m, args[1], next, visiting)
                                        && is_nonneg_on_finite(m, args[2], next, visiting)))
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }

            /// Whether `s` is a non-negative sum-of-squares containing `v_i * v_i`.
            fn sum_of_squares_contains(
                m: &Module,
                s: V,
                v_i: V,
                depth: u32,
                lm_info: &[Option<LmInfo>],
            ) -> bool {
                if depth == 0 {
                    return false;
                }
                let V::Inst(id) = s else { return false };
                let next = depth - 1;
                if let Some(info) = lm_info[id as usize] {
                    return same_abs(m, info.ma, info.mb) && same_abs(m, info.ma, v_i);
                }
                match &m.insts[id as usize].op {
                    Op::Bin(Bin::Mul, a, b) => same_abs(m, *a, *b) && same_abs(m, *a, v_i),
                    Op::Bin(Bin::Add, a, b) => {
                        let mut vis = Vec::new();
                        (sum_of_squares_contains(m, *a, v_i, next, lm_info)
                            && is_nonneg_on_finite(m, *b, 6, &mut vis))
                            || (sum_of_squares_contains(m, *b, v_i, next, lm_info)
                                && is_nonneg_on_finite(m, *a, 6, &mut vis))
                    }
                    Op::Select(_, t, f) => {
                        sum_of_squares_contains(m, *t, v_i, next, lm_info)
                            && sum_of_squares_contains(m, *f, v_i, next, lm_info)
                    }
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        if name == "dx.op.tertiary.f32"
                            && args.len() == 4
                            && m.int_value(args[0]) == Some(46)
                        {
                            let mut vis = Vec::new();
                            if same_abs(m, args[1], args[2]) {
                                if same_abs(m, args[1], v_i) {
                                    is_nonneg_on_finite(m, args[3], 6, &mut vis)
                                } else {
                                    sum_of_squares_contains(m, args[3], v_i, next, lm_info)
                                }
                            } else if is_nonneg_on_finite(m, args[1], 6, &mut vis)
                                && is_nonneg_on_finite(m, args[2], 6, &mut vis)
                            {
                                sum_of_squares_contains(m, args[3], v_i, next, lm_info)
                            } else {
                                false
                            }
                        } else if (name == "dx.op.dot2.f32"
                            && args.len() == 5
                            && m.int_value(args[0]) == Some(54))
                            || (name == "dx.op.dot3.f32"
                                && args.len() == 7
                                && m.int_value(args[0]) == Some(55))
                            || (name == "dx.op.dot4.f32"
                                && args.len() == 9
                                && m.int_value(args[0]) == Some(56))
                        {
                            let k = (args.len() - 1) / 2;
                            (0..k).all(|j| same_abs(m, args[1 + j], args[1 + k + j]))
                                && (0..k).any(|j| same_abs(m, args[1 + j], v_i))
                        } else if name == "dx.op.binary.f32"
                            && args.len() == 3
                            && m.int_value(args[0]) == Some(35)
                        {
                            let mut vis = Vec::new();
                            (sum_of_squares_contains(m, args[1], v_i, next, lm_info)
                                && is_nonneg_on_finite(m, args[2], 6, &mut vis))
                                || (sum_of_squares_contains(m, args[2], v_i, next, lm_info)
                                    && is_nonneg_on_finite(m, args[1], 6, &mut vis))
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            }

            let unary_op = |v: V, want: i64| -> Option<V> {
                let V::Inst(id) = v else { return None };
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    return None;
                };
                if self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(want)
                {
                    Some(args[1])
                } else {
                    None
                }
            };
            let binary_f32_op = |v: V, want: i64| -> Option<(V, V)> {
                let V::Inst(id) = v else { return None };
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    return None;
                };
                if self.funcs[*f as usize].name == "dx.op.binary.f32"
                    && args.len() == 3
                    && self.int_value(args[0]) == Some(want)
                {
                    Some((args[1], args[2]))
                } else {
                    None
                }
            };
            let is_never_neg_inf = |v: V| -> bool {
                // `FAbs(6)`, `Exp(21)`, `Sqrt(24)`, `Rsqrt(25)` can never produce `-Inf`
                // (only finite, `+Inf`, or `NaN`), so `FMin(v, finite_hi)` is always finite.
                let V::Inst(id) = v else { return false };
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    return false;
                };
                self.funcs[*f as usize].name == "dx.op.unary.f32"
                    && args.len() == 2
                    && matches!(self.int_value(args[0]), Some(6 | 21 | 24 | 25))
            };

            let mut users: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut and_users: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut clamp_and: Vec<Option<(V, V)>> = vec![None; n];
            let mut hwork = std::collections::VecDeque::new();
            let mut is_clamped_finite = vec![false; n];
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &u in blk.phis.iter().chain(&blk.body) {
                    let u_ty = &self.types[self.insts[u as usize].ty.0 as usize];
                    let is_f32 = *u_ty == TypeDef::Float;
                    let is_i32 = *u_ty == TypeDef::Int(32);
                    if !is_f32 && !is_i32 {
                        continue;
                    }
                    if is_f32 && self.is_provably_finite_f32(V::Inst(u), 8) {
                        is_clamped_finite[u as usize] = true;
                        continue;
                    }
                    let mut seed = false;
                    let mut track_edge = |opnd: V| {
                        if let V::Inst(v) = opnd
                            && is_tracked(v)
                        {
                            users[v as usize].push(u);
                        } else if let Some(k) = self.float_k(opnd)
                            && !k.is_finite()
                        {
                            seed = true;
                        }
                    };
                    let mut track_clamp_pair = |x1: V, x2: V| -> bool {
                        // `u` becomes hazardous from this inner FMax/FMin pair ONLY if BOTH
                        // `x1` and `x2` are hazardous. If either is a finite constant, the
                        // inner bound is guaranteed finite and no edge is needed.
                        if self.float_k(x1).is_some_and(f32::is_finite)
                            || self.float_k(x2).is_some_and(f32::is_finite)
                        {
                            return false;
                        }
                        let c1_haz = self.float_k(x1).is_some_and(|k| !k.is_finite());
                        let c2_haz = self.float_k(x2).is_some_and(|k| !k.is_finite());
                        if c1_haz && c2_haz {
                            return true;
                        }
                        clamp_and[u as usize] = Some((x1, x2));
                        if let V::Inst(v1) = x1
                            && is_tracked(v1)
                        {
                            and_users[v1 as usize].push(u);
                        }
                        if let V::Inst(v2) = x2
                            && is_tracked(v2)
                        {
                            and_users[v2 as usize].push(u);
                        }
                        false
                    };
                    match &self.insts[u as usize].op {
                        Op::Cast(Cast::SiToFp | Cast::UiToFp, _) if is_f32 => {}
                        Op::Cast(Cast::FpExt, x) if is_f32 => {
                            let ok = match *x {
                                V::Inst(hi) => match &self.insts[hi as usize].op {
                                    Op::Call(f, _) => {
                                        is_dxil_resource_load(self.funcs[*f as usize].name.as_str())
                                    }
                                    _ => false,
                                },
                                _ => false,
                            };
                            if !ok {
                                seed = true;
                            }
                        }
                        Op::Cast(Cast::Bitcast, x) => track_edge(*x),
                        Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) if is_f32 => {
                            track_edge(*a);
                            track_edge(*b);
                        }
                        Op::Bin(Bin::SDiv, num, den) if is_f32 => {
                            let mut vis = Vec::new();
                            if self
                                .float_k(*den)
                                .is_some_and(|k| k.is_finite() && k.abs() >= 1e-30)
                            {
                                track_edge(*num);
                            } else if let Some(exp_arg) = unary_op(*den, 21)
                                && is_nonneg_on_finite(self, exp_arg, 8, &mut vis)
                            {
                                // `exp2(x >= 0) in [1.0, +Inf]`, so `num / exp2(x)` is finite
                                // (including `num / +Inf == ±0.0`) for all finite `num` and `x`.
                                track_edge(*num);
                                track_edge(exp_arg);
                            } else if let V::Inst(di) = *den
                                && let Op::Bin(Bin::Add, a, b) = self.insts[di as usize].op
                                && let Some((p, exp_arg)) = unary_op(b, 21)
                                    .filter(|_| is_pos_nonzero_on_finite(self, a, 8, &mut vis))
                                    .map(|e| (a, e))
                                    .or_else(|| {
                                        vis.clear();
                                        unary_op(a, 21)
                                            .filter(|_| {
                                                is_pos_nonzero_on_finite(self, b, 8, &mut vis)
                                            })
                                            .map(|e| (b, e))
                                    })
                            {
                                // `p + exp2(x) in [1e-30, +Inf]` for ANY finite `x`, so
                                // `num / (p + exp2(x))` is finite for all finite `num`, `p`, `x`.
                                track_edge(*num);
                                track_edge(p);
                                track_edge(exp_arg);
                            } else if {
                                vis.clear();
                                is_pos_nonzero_on_finite(self, *den, 8, &mut vis)
                            } {
                                track_edge(*num);
                                track_edge(*den);
                            } else {
                                seed = true;
                            }
                        }
                        Op::Bin(Bin::And, x, y) if is_i32 => {
                            if self.int_value(*y) == Some(0x7FFF_FFFF) {
                                track_edge(*x);
                            } else if self.int_value(*x) == Some(0x7FFF_FFFF) {
                                track_edge(*y);
                            } else {
                                seed = true;
                            }
                        }
                        Op::Bin(Bin::Or, x, y) if is_i32 => {
                            if self.int_value(*y) == Some(0x8000_0000) {
                                track_edge(*x);
                            } else if self.int_value(*x) == Some(0x8000_0000) {
                                track_edge(*y);
                            } else {
                                seed = true;
                            }
                        }
                        Op::Bin(Bin::Xor, x, y) if is_i32 => {
                            if self.int_value(*y) == Some(0x8000_0000) {
                                track_edge(*x);
                            } else if self.int_value(*x) == Some(0x8000_0000) {
                                track_edge(*y);
                            } else {
                                seed = true;
                            }
                        }
                        Op::Select(_, t, f) => {
                            // Normalization `legacy_mul(v_i, Rsqrt(S))`: the normalization LM
                            // itself stays guarded for `0 * +Inf = 0`, while its output lies in
                            // `[-1, 1]` whenever `v_i` and all terms of `S` are finite.
                            let norm_terms = if let Some(info) = lm_info[u as usize] {
                                if info.c_ma.is_some()
                                    && let Some(s) = unary_op(info.mb, 25)
                                    && sum_of_squares_contains(self, s, info.ma, 8, &lm_info)
                                {
                                    Some((info.ma, s))
                                } else if info.c_mb.is_some()
                                    && let Some(s) = unary_op(info.ma, 25)
                                    && sum_of_squares_contains(self, s, info.mb, 8, &lm_info)
                                {
                                    Some((info.mb, s))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            if let Some((v_i, s)) = norm_terms {
                                track_edge(v_i);
                                track_edge(s);
                            } else {
                                track_edge(*t);
                                track_edge(*f);
                            }
                        }
                        Op::Phi(inc) => {
                            for &(val, _) in inc {
                                track_edge(val);
                            }
                        }
                        Op::Extract(agg, _) => {
                            let ok = if let V::Inst(ai) = *agg
                                && let Op::Call(f, _) = &self.insts[ai as usize].op
                            {
                                is_dxil_resource_load(self.funcs[*f as usize].name.as_str())
                            } else {
                                false
                            };
                            if !ok {
                                seed = true;
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            if is_dxil_resource_load(name) {
                                // DXIL resource/constant/vertex/texture load: non-hazard.
                            } else if name == "dx.op.legacyF16ToF32" && args.len() == 2 {
                                // Non-hazard when unpacking from DXIL resource loads, finite
                                // f16 constants, or finite-bounded `legacyF32ToF16`/`fptrunc`
                                // (through `select`/`phi`/pack/extract carriers).
                                let mut f16_vis = Vec::new();
                                let mut f16_deps = Vec::new();
                                if collect_f16_sources(
                                    self,
                                    args[1],
                                    false,
                                    8,
                                    &mut f16_vis,
                                    &mut f16_deps,
                                    &is_dxil_resource_load,
                                    &is_lane_move,
                                ) {
                                    for d in f16_deps {
                                        track_edge(d);
                                    }
                                } else {
                                    seed = true;
                                }
                            } else if is_lane_move(name) && args.len() >= 2 {
                                track_edge(args[1]);
                            } else if is_f32 && name == "dx.op.unary.f32" && args.len() == 2 {
                                match self.int_value(args[0]) {
                                    Some(7) => {} // Saturate kills Inf/NaN.
                                    Some(6 | 12 | 13 | 22 | 26 | 27 | 28 | 29) => {
                                        track_edge(args[1]);
                                    }
                                    Some(21) => {
                                        // `exp2(x)` is finite whenever `x <= 127.0` on finite inputs.
                                        let mut vis = Vec::new();
                                        if is_upper_bounded_on_finite(self, args[1], 127.0, 8, &mut vis) {
                                            track_edge(args[1]);
                                        } else {
                                            seed = true;
                                        }
                                    }
                                    Some(23) => {
                                        // `log2(x)` is finite whenever `x >= 1e-30` on finite inputs.
                                        let mut vis = Vec::new();
                                        if is_pos_nonzero_on_finite(self, args[1], 8, &mut vis) {
                                            track_edge(args[1]);
                                        } else {
                                            seed = true;
                                        }
                                    }
                                    Some(24) => {
                                        // Non-negative finite `sqrt(arg)` (including `sqrt(-0.0) == -0.0`)
                                        // cannot produce Inf/NaN from finite inputs.
                                        let mut vis = Vec::new();
                                        if is_nonneg_on_finite(self, args[1], 8, &mut vis) {
                                            track_edge(args[1]);
                                        } else {
                                            seed = true;
                                        }
                                    }
                                    Some(25) => {
                                        // `rsqrt(x)` is finite (and strictly positive) whenever
                                        // `x >= 1e-30` on finite inputs.
                                        let mut vis = Vec::new();
                                        if is_pos_nonzero_on_finite(self, args[1], 8, &mut vis) {
                                            track_edge(args[1]);
                                        } else {
                                            seed = true;
                                        }
                                    }
                                    _ => seed = true,
                                }
                            } else if is_f32 && name == "dx.op.binary.f32" && args.len() == 3 {
                                match self.int_value(args[0]) {
                                    Some(35) => {
                                        // FMax: two-sided `FMax(FMin(x1, x2), lo)` is finite
                                        // whenever `lo` is finite and at least one of `x1, x2` is finite.
                                        if let Some((x1, x2)) = binary_f32_op(args[1], 36) {
                                            track_edge(args[2]);
                                            if track_clamp_pair(x1, x2) {
                                                seed = true;
                                            }
                                        } else if let Some((x1, x2)) = binary_f32_op(args[2], 36) {
                                            track_edge(args[1]);
                                            if track_clamp_pair(x1, x2) {
                                                seed = true;
                                            }
                                        } else if let Some(log_arg) = unary_op(args[1], 23) {
                                            // `log2(finite) <= 128` (never `+Inf`), so `FMax(log2(y), lo)`
                                            // is finite whenever `y` and `lo` are finite.
                                            track_edge(log_arg);
                                            track_edge(args[2]);
                                        } else if let Some(log_arg) = unary_op(args[2], 23) {
                                            track_edge(log_arg);
                                            track_edge(args[1]);
                                        } else {
                                            track_edge(args[1]);
                                            track_edge(args[2]);
                                        }
                                    }
                                    Some(36) => {
                                        // FMin: two-sided `FMin(FMax(x1, x2), hi)` is finite
                                        // whenever `hi` is finite and at least one of `x1, x2` is finite.
                                        if let Some((x1, x2)) = binary_f32_op(args[1], 35) {
                                            track_edge(args[2]);
                                            if track_clamp_pair(x1, x2) {
                                                seed = true;
                                            }
                                        } else if let Some((x1, x2)) = binary_f32_op(args[2], 35) {
                                            track_edge(args[1]);
                                            if track_clamp_pair(x1, x2) {
                                                seed = true;
                                            }
                                        } else if is_never_neg_inf(args[1]) {
                                            track_edge(args[2]);
                                        } else if is_never_neg_inf(args[2]) {
                                            track_edge(args[1]);
                                        } else {
                                            track_edge(args[1]);
                                            track_edge(args[2]);
                                        }
                                    }
                                    _ => seed = true,
                                }
                            } else if is_f32
                                && name == "dx.op.tertiary.f32"
                                && args.len() == 4
                                && self.int_value(args[0]) == Some(46)
                            {
                                track_edge(args[1]);
                                track_edge(args[2]);
                                track_edge(args[3]);
                            } else if is_f32
                                && ((name == "dx.op.dot2.f32"
                                    && args.len() == 5
                                    && self.int_value(args[0]) == Some(54))
                                    || (name == "dx.op.dot3.f32"
                                        && args.len() == 7
                                        && self.int_value(args[0]) == Some(55))
                                    || (name == "dx.op.dot4.f32"
                                        && args.len() == 9
                                        && self.int_value(args[0]) == Some(56)))
                            {
                                for &a in &args[1..] {
                                    track_edge(a);
                                }
                            } else {
                                seed = true;
                            }
                        }
                        _ => seed = true,
                    }
                    if seed && !hazard[u as usize] {
                        hazard[u as usize] = true;
                        hwork.push_back(u);
                    }
                }
            }
            while let Some(v) = hwork.pop_front() {
                for &u in &users[v as usize] {
                    if !hazard[u as usize] && !is_clamped_finite[u as usize] {
                        hazard[u as usize] = true;
                        hwork.push_back(u);
                    }
                }
                for &u in &and_users[v as usize] {
                    if !hazard[u as usize]
                        && !is_clamped_finite[u as usize]
                        && let Some((x1, x2)) = clamp_and[u as usize]
                    {
                        let h1 = match x1 {
                            V::Inst(id) => hazard[id as usize],
                            _ => self.float_k(x1).is_none_or(|k| !k.is_finite()),
                        };
                        let h2 = match x2 {
                            V::Inst(id) => hazard[id as usize],
                            _ => self.float_k(x2).is_none_or(|k| !k.is_finite()),
                        };
                        if h1 && h2 {
                            hazard[u as usize] = true;
                            hwork.push_back(u);
                        }
                    }
                }
            }
        }
        let is_haz = |m: &Self, v: V| -> bool {
            if let Some(k) = m.float_k(v) {
                return !k.is_finite();
            }
            match v {
                V::Inst(id) => hazard[id as usize],
                _ => true,
            }
        };

        let is_rsqrt_of_finite = |m: &Self, v: V, allow_nonhaz: bool| -> bool {
            let V::Inst(id) = v else { return false };
            let Op::Call(f, args) = &m.insts[id as usize].op else {
                return false;
            };
            m.funcs[*f as usize].name == "dx.op.unary.f32"
                && args.len() == 2
                && m.int_value(args[0]) == Some(25)
                && (m.is_provably_finite_f32(args[1], 8)
                    || (allow_nonhaz && nv_nonhaz && !is_haz(m, args[1])))
        };

        let mut repl: Vec<Option<V>> = vec![None; n];
        let mut any_repl = false;
        let mut changed = false;
        for &id in &lm_ids {
            let info = lm_info[id as usize].expect("lm_info");
            if sensitive[id as usize] {
                // Zero-sign-sensitive: only use Layer-1 (100% bit-exact for all 2^32 patterns)
                // `Rsqrt(provably_finite) != 0.0` to drop dead zero checks.
                let nz1_a = is_rsqrt_of_finite(self, info.ma, false);
                let nz1_b = is_rsqrt_of_finite(self, info.mb, false);
                match (info.c_ma, info.c_mb) {
                    (Some(_), None) if nz1_a => {
                        repl[id as usize] = Some(V::Inst(info.prod));
                        any_repl = true;
                        changed = true;
                    }
                    (None, Some(_)) if nz1_b => {
                        repl[id as usize] = Some(V::Inst(info.prod));
                        any_repl = true;
                        changed = true;
                    }
                    (Some(_), Some(c_mb)) if nz1_a && !nz1_b => {
                        let Op::Select(ref mut cond, _, _) = self.insts[id as usize].op else {
                            unreachable!()
                        };
                        *cond = c_mb;
                        changed = true;
                    }
                    (Some(c_ma), Some(_)) if nz1_b && !nz1_a => {
                        let Op::Select(ref mut cond, _, _) = self.insts[id as usize].op else {
                            unreachable!()
                        };
                        *cond = c_ma;
                        changed = true;
                    }
                    (Some(_), Some(_)) if nz1_a && nz1_b => {
                        repl[id as usize] = Some(V::Inst(info.prod));
                        any_repl = true;
                        changed = true;
                    }
                    _ => {}
                }
                continue;
            }
            let never_zero_a = is_rsqrt_of_finite(self, info.ma, true);
            let never_zero_b = is_rsqrt_of_finite(self, info.mb, true);
            let nz_a = self.is_provably_nonzero_finite_f32(info.ma);
            let nz_b = self.is_provably_nonzero_finite_f32(info.mb);
            let fin_a = nz_a
                || self.is_provably_finite_f32(info.ma, 8)
                || (nv_nonhaz && !is_haz(self, info.ma));
            let fin_b = nz_b
                || self.is_provably_finite_f32(info.mb, 8)
                || (nv_nonhaz && !is_haz(self, info.mb));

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

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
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
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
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
                    && c_doms_u(u)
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
                    && c_doms_u(u)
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
                    }
                }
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

    /// Declares (or reuses) `dx.op.tertiary.f32(i32, f32, f32, f32) -> f32`
    /// and keeps `effects` in sync with `self.funcs`.
    fn ensure_dx_op_tertiary_f32(&mut self, effects: &mut Vec<Effect>) -> u32 {
        if let Some(&id) = self.func_ids.get("dx.op.tertiary.f32") {
            return id;
        }
        let i32t = self.int(32);
        let f32t = self.float();
        let fty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        self.ptr(fty);
        let V::Func(id) = self.function("dx.op.tertiary.f32", fty, Some(Attr::ReadNone), false)
        else {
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

    /// Fuses same-block single-use `fmul(a, b)` feeding `fadd`/`fsub` into
    /// `dx.op.tertiary.f32(FMad=46, ...)`. Running after `simplify_legacy_mul`
    /// captures both originally unfused pairs and newly unlocked products.
    fn fuse_fmad(&mut self, effects: &mut Vec<Effect>) -> bool {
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
        let mut def_block = vec![usize::MAX; n_insts];
        let mut uses = vec![0u32; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                def_block[id as usize] = b;
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize] = uses[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                uses[src as usize] = uses[src as usize].saturating_add(1);
            }
        }

        let is_fneg = |m: &Self, v: V| -> Option<V> {
            let V::Inst(j) = v else { return None };
            if m.insts[j as usize].ty != f32t {
                return None;
            }
            match m.insts[j as usize].op {
                Op::Bin(Bin::Sub, z, inner)
                    if m.float_k(z).is_some_and(|k| k.to_bits() == 0x8000_0000) =>
                {
                    Some(inner)
                }
                _ => None,
            }
        };
        let is_single_use_same_bb_fmul = |m: &Self, v: V, blk_idx: usize| -> Option<(u32, V, V)> {
            let V::Inst(mid) = v else { return None };
            if def_block[mid as usize] != blk_idx
                || uses[mid as usize] != 1
                || m.insts[mid as usize].ty != f32t
            {
                return None;
            }
            match m.insts[mid as usize].op {
                Op::Bin(Bin::Mul, a, b) => Some((mid, a, b)),
                _ => None,
            }
        };

        enum FmadPlan {
            Direct { id: u32, a: V, b: V, c: V },
            ConstNegC { id: u32, a: V, b: V, c_bits: u32 },
            ConstNegA { id: u32, a_bits: u32, b: V, c: V },
            ConstNegB { id: u32, a: V, b_bits: u32, c: V },
            NegC { blk: usize, id: u32, a: V, b: V, c_orig: V },
            NegA { blk: usize, id: u32, a_orig: V, b: V, c: V },
        }

        let mut plans: Vec<FmadPlan> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if self.insts[id as usize].ty != f32t {
                    continue;
                }
                match self.insts[id as usize].op {
                    Op::Bin(Bin::Add, x, y) => {
                        if let Some((_, a, bb)) = is_single_use_same_bb_fmul(self, x, b) {
                            plans.push(FmadPlan::Direct { id, a, b: bb, c: y });
                        } else if let Some((_, a, bb)) = is_single_use_same_bb_fmul(self, y, b) {
                            plans.push(FmadPlan::Direct { id, a, b: bb, c: x });
                        }
                    }
                    Op::Bin(Bin::Sub, x, y) => {
                        if let Some((_, a, bb)) = is_single_use_same_bb_fmul(self, x, b) {
                            if self.float_k(y).is_some_and(|k| k == 0.0) {
                                continue;
                            }
                            if let Some(k) = self.float_k(y) {
                                plans.push(FmadPlan::ConstNegC {
                                    id,
                                    a,
                                    b: bb,
                                    c_bits: k.to_bits() ^ 0x8000_0000,
                                });
                            } else if let Some(inner) = is_fneg(self, y) {
                                plans.push(FmadPlan::Direct { id, a, b: bb, c: inner });
                            } else {
                                plans.push(FmadPlan::NegC { blk: b, id, a, b: bb, c_orig: y });
                            }
                        } else if let Some((_, a, bb)) = is_single_use_same_bb_fmul(self, y, b) {
                            if self.float_k(x).is_some_and(|k| k == 0.0) {
                                continue;
                            }
                            if let Some(k) = self.float_k(a) {
                                plans.push(FmadPlan::ConstNegA {
                                    id,
                                    a_bits: k.to_bits() ^ 0x8000_0000,
                                    b: bb,
                                    c: x,
                                });
                            } else if let Some(k) = self.float_k(bb) {
                                plans.push(FmadPlan::ConstNegB {
                                    id,
                                    a,
                                    b_bits: k.to_bits() ^ 0x8000_0000,
                                    c: x,
                                });
                            } else if let Some(inner) = is_fneg(self, a) {
                                plans.push(FmadPlan::Direct { id, a: inner, b: bb, c: x });
                            } else if let Some(inner) = is_fneg(self, bb) {
                                plans.push(FmadPlan::Direct { id, a, b: inner, c: x });
                            } else {
                                plans.push(FmadPlan::NegA { blk: b, id, a_orig: a, b: bb, c: x });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let tert_fn = self.ensure_dx_op_tertiary_f32(effects);
        let op46 = self.i32(46);
        let neg_zero = self.f32(0x8000_0000);
        let mut insert_before: FxHashMap<usize, Vec<(u32, u32)>> = FxHashMap::default();
        for plan in plans {
            match plan {
                FmadPlan::Direct { id, a, b, c } => {
                    self.insts[id as usize].op = Op::Call(tert_fn, vec![op46, a, b, c]);
                }
                FmadPlan::ConstNegC { id, a, b, c_bits } => {
                    let neg_c = self.f32(c_bits);
                    self.insts[id as usize].op = Op::Call(tert_fn, vec![op46, a, b, neg_c]);
                }
                FmadPlan::ConstNegA { id, a_bits, b, c } => {
                    let neg_a = self.f32(a_bits);
                    self.insts[id as usize].op = Op::Call(tert_fn, vec![op46, neg_a, b, c]);
                }
                FmadPlan::ConstNegB { id, a, b_bits, c } => {
                    let neg_b = self.f32(b_bits);
                    self.insts[id as usize].op = Op::Call(tert_fn, vec![op46, a, neg_b, c]);
                }
                FmadPlan::NegC { blk, id, a, b, c_orig } => {
                    let neg_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: f32t,
                        op: Op::Bin(Bin::Sub, neg_zero, c_orig),
                    });
                    insert_before.entry(blk).or_default().push((id, neg_id));
                    self.insts[id as usize].op =
                        Op::Call(tert_fn, vec![op46, a, b, V::Inst(neg_id)]);
                }
                FmadPlan::NegA { blk, id, a_orig, b, c } => {
                    let neg_id = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: f32t,
                        op: Op::Bin(Bin::Sub, neg_zero, a_orig),
                    });
                    insert_before.entry(blk).or_default().push((id, neg_id));
                    self.insts[id as usize].op =
                        Op::Call(tert_fn, vec![op46, V::Inst(neg_id), b, c]);
                }
            }
        }
        for (blk_idx, pairs) in insert_before {
            let mut before_map: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
            for (before_id, new_id) in pairs {
                before_map.entry(before_id).or_default().push(new_id);
            }
            let old = std::mem::take(&mut self.blocks[blk_idx].body);
            let mut next = Vec::with_capacity(old.len() + before_map.len());
            for id in old {
                if let Some(added) = before_map.get(&id) {
                    next.extend_from_slice(added);
                }
                next.push(id);
            }
            self.blocks[blk_idx].body = next;
        }
        true
    }

    /// Sinks pure entry-block `dx.op.loadInput.*` calls (and an optional
    /// single-use entry-block `bitcast` of one) down to the lowest common
    /// dominator of their uses outside every natural loop (and right before
    /// their earliest use inside the target block), slashing entry-to-use live
    /// ranges on heavy pixel shaders.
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
                        if let V::Inst(src) = v {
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
            // or `loadInput.f16 -> fpext f32 -> bitcast i32`.
            let mut chain = vec![id];
            let mut cur = id;
            for _ in 0..2 {
                let csites = &use_sites[cur as usize];
                if csites.len() == 1
                    && csites[0].0 == 0
                    && csites[0].2 != u32::MAX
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
            let leaf = *grp.last().expect("non-empty group");
            let sites = &use_sites[leaf as usize];
            if sites.is_empty() {
                continue;
            }
            let mut target = sites[0].0;
            for &(ub, _, _) in &sites[1..] {
                target = tree.lca(target, ub);
            }
            while target != 0 && in_any_loop[target] {
                target = tree.idom[target];
            }
            // Find the earliest body use in `target` (if any).
            let earliest_in_target = sites
                .iter()
                .filter(|&&(ub, pos, uid)| ub == target && pos != usize::MAX && uid != u32::MAX)
                .min_by_key(|&&(_, pos, _)| pos)
                .map(|&(_, pos, uid)| (pos, uid));

            if target == 0 {
                let leaf_pos = body_pos[leaf as usize];
                match earliest_in_target {
                    Some((pos, anchor_uid)) => {
                        // Already adjacent right before its first use? Skip.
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
    fn drop_unused_functions(&mut self) {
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
            Op::Cmp(p, a, b) => RefKey::Cmp(*p, *a, *b),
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
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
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
        for flag in [DEAD, FOLD, FIRST, 0] {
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

        // Expected surviving rawBufferLoad.i32 calls (17 total):
        //  1) h_tbl @ c0 mask=15 (r_wide; r_n1 & r_n3 narrowed into it!)
        //  2) h_tbl @ c0 mask=1  (r_status; kept because lane 4 status is extracted!)
        //  3) h_tbl @ base16 mask=15 align=16 (4 scalar loads coalesced into 1!)
        //  4) h_heap @ base16 mask=3 align=16 (2 direct heap_view_slot scalar loads coalesced!)
        //  5) h_const @ at_sel mask=3 align=16 (generic heap raw SRV coalesced!)
        //  6-7) h_heap_uav @ c0 mask=1 AND c4 mask=1 (heap UAV NOT coalesced!)
        //  8-9) h_tbl @ cl0 mask=1 AND h_tbl @ cl1 mask=1 (separately clamped UMin NOT coalesced!)
        // 10-11) h_heap @ c36 mask=1 AND h_heap @ c32 mask=1 (AlignedGranule16 reverse order NOT coalesced!)
        // 12) h_tbl @ c32 mask=3 align=16 (HostTable reverse order hoists c32 before c36 & coalesces!)
        // 13) h_tbl @ c64 mask=3 align=16 (HostTable coalesces across 26 padding ops!)
        // 14-15) h_heap @ c64 mask=1 AND h_heap @ c68 mask=1 (AlignedGranule16 distance > 24 NOT coalesced!)
        // 16) h_uav @ c0 mask=15 (uav_n_before narrowed into it!)
        // 17) h_uav @ c0 mask=1  (after store, NOT narrowed across store!)
        assert_eq!(
            raw_loads.len(),
            17,
            "unexpected rawBufferLoad.i32 count: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == base16 && mk == 15 && al == 16),
            "4 adjacent SLOT_TABLES scalar loads must coalesce to mask=15, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_heap && off == base16 && mk == 3 && al == 16),
            "2 adjacent direct heap_view_slot scalar loads must coalesce to mask=3, align=16: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_const && off == at_sel && mk == 3 && al == 16),
            "generic heap raw SRV (`props0 == 11`) must coalesce to mask=3, align=16: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, _, mk, _)| h == h_heap_uav && mk == 1).count(),
            2,
            "heap UAV (`props0 == 0x100b`) must NOT coalesce: {raw_loads:?}"
        );
        assert_eq!(
            raw_loads.iter().filter(|&&(h, off, _, _)| h == h_tbl && (off == cl0 || off == cl1)).count(),
            2,
            "separately clamped UMin offsets must NOT coalesce: {raw_loads:?}"
        );
        assert!(
            raw_loads.iter().any(|&(h, off, mk, al)| h == h_tbl && off == c64 && mk == 3 && al == 16),
            "HostTable loads separated by 26 body instructions must coalesce: {raw_loads:?}"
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

        assert!(k.m.is_provably_nonneg_f32(sat, 6));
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

        // 2. Under ALL, `IULT` no-wrap fold also strips all 3 redundant `shifted()` wrap checks and UMin clamps!
        let (masks_all, cmps_all) = build_and_count(ALL, 0xFFF0, 0xFFF0, 0x7FFF_FFC0, &[0, 4, 8]);
        assert_eq!(masks_all, vec![15, 7], "bounded loads must coalesce to mask=7 under ALL");
        assert_eq!(cmps_all, 0, "provably non-wrapping shifted() wrap checks must fold away");

        // 3. NEGATIVE (boundary clamp): base <= 0x0FF0, shift <= 0x0000, guard = 0x0FF8:
        //    delta=0 -> max 0x0FF0 <= 0x0FF8, delta=4 -> max 0x0FF4 <= 0x0FF8 (SAFE to coalesce to mask=3),
        //    delta=8 -> max 0x0FF8 <= 0x0FF8 (SAFE to coalesce to mask=7),
        //    delta=12 -> max 0x0FFC > 0x0FF8 (MUST NOT coalesce lane +12 across clamp!).
        let (masks_bnd, _) = build_and_count(LOADS, 0x0FF0, 0, 0x0FF8, &[0, 4, 8, 12]);
        assert_eq!(masks_bnd, vec![15, 7, 1], "lane crossing UMin clamp boundary must NOT coalesce");

        // 4. NEGATIVE (base u32 wraparound): unbounded base + bounded shift -> MUST NOT coalesce!
        let (masks_wrap_b, _) = build_and_count(ALL, u32::MAX, 12, 0x7FFF_FFC0, &[24, 28]);
        assert_eq!(masks_wrap_b, vec![15, 1, 1], "unbounded base that may wrap u32 must NOT coalesce");

        // 5. NEGATIVE (shift u32 wraparound): bounded base + unbounded shift -> MUST NOT coalesce!
        let (masks_wrap_s, _) = build_and_count(ALL, 0xFFF0, u32::MAX, 0x7FFF_FFC0, &[0, 4]);
        assert_eq!(masks_wrap_s, vec![15, 1, 1], "unbounded shift that may wrap u32 must NOT coalesce");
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
        assert_eq!(run_case(2, 3), (0, 0), "Layer 2 (bits=2): rawBufferLoad * rawBufferLoad -> Saturate folds");
        assert_eq!(run_case(0, 3), (1, 2), "Layer 2 (bits=0): rawBufferLoad * rawBufferLoad stays 2-cmp");
        assert_eq!(run_case(2, 4), (1, 1), "Layer 2 (bits=2): rawBufferLoad * rsqrt keeps 1-cmp guard");
        assert_eq!(run_case(2, 5), (1, 1), "Layer 2 (bits=2): rawBufferLoad * fdiv keeps 1-cmp guard");
        assert_eq!(run_case(2, 6), (1, 1), "Layer 2 (bits=2): rawBufferLoad * log2 keeps 1-cmp guard");
        assert_eq!(run_case(2, 7), (1, 2), "Layer 2 (bits=2): direct float storeOutput stays zero-sign-sensitive");
        assert_eq!(run_case(2, 8), (0, 0), "Layer 2 (bits=2): legacyF16ToF32 unpacked from rawBufferLoad is non-hazard");
        assert_eq!(run_case(2, 9), (1, 1), "Layer 2 (bits=2): legacyF16ToF32 of non-half-word shift stays hazard");
        assert_eq!(run_case(2, 10), (1, 1), "Layer 2 (bits=2): legacyF16ToF32 of computed i32 stays hazard (1-cmp guard)");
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

        // Only the 3 truly hazardous LMs must remain:
        // 1) `lm_fix1_keep` (`Sqrt(x)` of possibly-negative x)
        // 2) `norm_x` (`x * Rsqrt(sum_sq)` itself, guarding `0 * +Inf = 0`)
        // 3) `lm_fix5_keep` (`fdiv(1.0, x)` of possibly-zero x)
        let surviving_lm_selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(_, _, _)))
            .count();
        assert_eq!(
            surviving_lm_selects, 3,
            "exactly 3 truly hazardous legacy_mul selects must survive (Sqrt(x), norm_x, 1/x)"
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

        // Pass `FOLD | REUSE | LOADS | DEAD` (without FIXED so `hoist_host_tables`
        // doesn't independently move `t252` before testing `licm`'s discard barrier).
        m.optimise(FOLD | REUSE | LOADS | DEAD);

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

        // Inside `b_then`: `int_fabs`, `double_fneg`, `fmul + fadd` -> `FMad`, `wf_k` const-folded.
        let bits = m.cast(b_then, Cast::Bitcast, in2, i32t);
        let masked = m.bin(b_then, Bin::And, bits, kabs);
        let abs_f = m.cast(b_then, Cast::Bitcast, masked, f32t);
        let neg1 = m.bin(b_then, Bin::Sub, f0_neg, in0);
        let neg2 = m.bin(b_then, Bin::Sub, f0_neg, neg1);
        let prod = m.bin(b_then, Bin::Mul, neg2, abs_f);
        let sum = m.bin(b_then, Bin::Add, prod, f2);
        let wf_f = m.cast(b_then, Cast::UiToFp, wf_k, f32t);
        let res = m.bin(b_then, Bin::Add, sum, wf_f);
        let op5 = m.i32(5);
        m.call(b_then, f_out, vec![op5, c0, c0, i8_0, res]);
        m.terminate(b_then, Term::Br(b_join));

        m.call(b_join, f_out, vec![op5, c0, c0, i8_1, in1]);
        m.terminate(b_join, Term::Ret);
        let _ = i1t;

        m.optimise(ALL);
        m.write();

        // 1. `in0` and `in2` must have sunk out of `b0` into `b_then`!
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

        // 2. `int_fabs` -> `dx.op.unary.f32(6)`, `fmul+fadd` -> `dx.op.tertiary.f32(46)`.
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
        assert!(has_fmad, "single-use same-BB fmul+fadd must fuse to FMad(46)");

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
}
