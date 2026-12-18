//! Loops that count to a literal: a loop whose one back edge is taken on a
//! compare of a counter with a constant, where the counter starts at a
//! constant and is stepped by a constant once a pass, ends after a number
//! of passes the code states. The lowering leaves the iteration limit
//! (`lower::LOOP_LIMIT`) off such a loop: the limit is for a loop whose end
//! depends on data, and it cut these short where the title counts past it
//! (three pixel programs that take 1,024 samples a pixel were left after
//! 128: a run's loop report).
//!
//! The shape, on the IR's values: the header has one back edge, from a
//! block that ends in `s_cbranch_scc0` or `s_cbranch_scc1`; SCC there is
//! made by `s_cmp_*` or `s_cmpk_*` (32 bits) of a value with a constant;
//! that value is one of the header's joins plus a constant (through
//! `s_add_*`, `s_sub_*`, `s_addk_i32` of constants and plain copies: a
//! loop the title's compiler unrolled steps its counter several times a
//! pass), and the join takes a constant from every entry and itself plus a
//! constant from the back edge. The values are SSA, so each is that
//! function of the join wherever its instruction stands in the loop; a
//! scalar instruction runs in every thread that reaches it
//! (`structure::Structured::guards`), so every thread makes the same
//! passes.

use super::bitcode::FxHashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// The most passes a count is followed for. A loop that counts further is
/// not told from one that does not end, and keeps the limit.
const FOLLOWED: u32 = 1 << 20;

#[derive(Clone, Copy)]
enum Rel {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

fn holds(rel: Rel, signed: bool, a: u32, b: u32) -> bool {
    let order = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        Rel::Eq => order.is_eq(),
        Rel::Ne => order.is_ne(),
        Rel::Gt => order.is_gt(),
        Rel::Ge => order.is_ge(),
        Rel::Lt => order.is_lt(),
        Rel::Le => order.is_le(),
    }
}

fn flip(rel: Rel) -> Rel {
    match rel {
        Rel::Eq => Rel::Eq,
        Rel::Ne => Rel::Ne,
        Rel::Gt => Rel::Lt,
        Rel::Ge => Rel::Le,
        Rel::Lt => Rel::Gt,
        Rel::Le => Rel::Ge,
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

fn immediate_half(op: Operand, half: u8) -> Option<u32> {
    match op {
        // 64-bit inline integer constants sign-extend into the high 32-bit half;
        // 32-bit inline literals zero-extend into the high 32-bit half.
        Operand::Const(c @ 128..=208) => {
            let v = crate::resource::inline(c)?;
            Some(if half == 0 { v } else { (v as i32 >> 31) as u32 })
        }
        Operand::Literal(n) => Some(if half == 0 { n } else { 0 }),
        _ => None,
    }
}

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
    let (rel, signed, v, Ok(k)) = compare_any(inst)? else { return None };
    Some((rel, signed, k, v))
}

/// A 32-bit scalar compare: `(rel, signed, lhs, rhs)` where `rhs` is
/// either an inline/literal constant (`Ok(k)`) or a second scalar register (`Err(v)`).
fn compare_any(inst: &Inst) -> Option<(Rel, bool, Value, Result<u32, Value>)> {
    let name = inst.name();
    let (immediate_form, rest) = match name.strip_prefix("s_cmpk_") {
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix("s_cmp_")?),
    };
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        _ => return None,
    };
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => {
            let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
            let c = if signed { *k as i16 as i32 as u32 } else { u32::from(*k) };
            Some((rel, signed, *v, Ok(c)))
        }
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) if immediate(*k).is_some() => {
            let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
            Some((rel, signed, *v, Ok(immediate(*k)?)))
        }
        (false, [k, Operand::Scalar { dwords: 1, .. }], _) if immediate(*k).is_some() => {
            let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
            Some((flip(rel), signed, *v, Ok(immediate(*k)?)))
        }
        (false, [Operand::Scalar { code: c0, dwords: 1 }, Operand::Scalar { code: c1, dwords: 1 }], _) => {
            let v0 = inst.read(Reg::S(*c0))?;
            let v1 = inst.read(Reg::S(*c1))?;
            Some((rel, signed, v0, Err(v1)))
        }
        _ => None,
    }
}

/// A register stepped by a constant: the value stepped and the step.
fn stepped(inst: &Inst) -> Option<(Value, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let [(Reg::S(_), from)] = inst.reads.as_slice() else { return None };
    let step = match (inst.name(), src.as_slice(), imm) {
        ("s_add_i32" | "s_add_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
        | ("s_add_i32" | "s_add_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => immediate(*k)?,
        ("s_sub_i32" | "s_sub_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?.wrapping_neg(),
        ("s_addk_i32", [], Some(k)) => *k as i16 as i32 as u32,
        _ => return None,
    };
    (step != 0).then_some((*from, step))
}

/// A program's values by the instruction that makes each.
pub(super) struct Counted<'a> {
    p: &'a Program,
    made: FxHashMap<Value, (usize, usize)>,
    guards: Option<&'a [Vec<Option<crate::structure::Bool>>]>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(
        p: &'a Program,
        guards: Option<&'a [Vec<Option<crate::structure::Bool>>]>,
    ) -> Self {
        let mut made = FxHashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, made, guards }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.made.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// `v`, or the value it is a plain copy of (`s_mov_b32` of a register).
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            let Some(inst) = self.inst(v) else { break };
            let Fields::Sop { src, .. } = &inst.fields else { break };
            let ("s_mov_b32", [Operand::Scalar { dwords: 1, .. }], [(Reg::S(_), from)]) =
                (inst.name(), src.as_slice(), inst.reads.as_slice())
            else {
                break;
            };
            v = *from;
        }
        v
    }

    /// `v` as a value plus a constant: the value under its constant steps
    /// and plain copies.
    fn plus(&self, v: Value) -> (Value, u32) {
        let (mut v, mut by) = (self.source(v), 0u32);
        for _ in 0..64 {
            let Some((from, step)) = self.inst(v).and_then(stepped) else { break };
            by = by.wrapping_add(step);
            v = self.source(from);
        }
        (v, by)
    }

    /// The constant `v` is, where one instruction says so.
    fn constant(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k),
            ("s_movk_i32", [], Some(k)) => Some(*k as i16 as i32 as u32),
            _ => None,
        }
    }

    /// Sound unsigned upper bound for `v` through literals, `s_min_u32`,
    /// `s_and_b32`, and `s_lshr_b32` by a non-zero literal.
    fn upper_bound(&self, v: Value, depth: u32) -> Option<u32> {
        let v = self.source(v);
        if let Some(k) = self.constant(v) {
            return Some(k);
        }
        if depth == 0 {
            return None;
        }
        let inst = self.inst(v)?;
        let Fields::Sop { src, .. } = &inst.fields else { return None };
        let op_bound = |op: Operand| -> Option<u32> {
            if let Some(k) = immediate(op) {
                return Some(k);
            }
            if let Operand::Scalar { code, dwords: 1 } = op {
                let sv = inst.read(Reg::S(code))?;
                return self.upper_bound(sv, depth - 1);
            }
            None
        };
        match (inst.name(), src.as_slice()) {
            ("s_min_u32" | "s_and_b32", [a, b]) => match (op_bound(*a), op_bound(*b)) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            ("s_lshr_b32", [a, b]) => {
                let sh = immediate(*b)? & 31;
                if sh == 0 {
                    op_bound(*a)
                } else {
                    Some(op_bound(*a).unwrap_or(u32::MAX) >> sh)
                }
            }
            _ => None,
        }
    }

    /// Whether `cur` is produced by draining a 32-bit bitmask from `target_phi`
    /// such that every non-zero value strictly loses at least one set bit (or
    /// shifts right by `>= 1`), guaranteeing termination in `<= 32` passes:
    /// - `s_bitset0_b32 m, s_ff1_i32_b32(m)`
    /// - `s_andn2_b32 m, (1 << s_ff1_i32_b32(m))`
    /// - `s_xor_b32 m, (1 << s_ff1_i32_b32(m))`
    /// - `s_and_b32 m, (m - 1)` (Kernighan lowest-bit clear)
    /// - `s_lshr_b32 m, k` (`1 <= (k & 31) <= 31`)
    ///
    /// Also looks through `v_readfirstlane_b32` scalarizing a uniform VGPR
    /// bitmask when `target_phi` is updated via an unguarded copy from the
    /// drained scalar in the branch/latch block.
    fn bitmask_source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            v = self.source(v);
            let Some(inst) = self.inst(v) else { break };
            if inst.name() == "v_readfirstlane_b32"
                && let Fields::Valu(valu) = &inst.fields
                && let [Operand::Vector { reg, dwords: 1 }] = valu.src.as_slice()
                && let Some(src_v) = inst.read(Reg::V(*reg))
            {
                v = src_v;
                continue;
            }
            break;
        }
        v
    }

    fn is_bitmask_drain(&self, cur: Value, target_phi: Value, depth: u32) -> bool {
        if depth == 0 {
            return false;
        }
        let v = self.source(cur);
        let Some(inst) = self.inst(v) else {
            return false;
        };
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return false;
        };
        let reaches_phi = |base: Value| -> bool {
            let b = self.bitmask_source(base);
            b == target_phi || self.is_bitmask_drain(b, target_phi, depth - 1)
        };
        let is_one_shl_ff1_of = |bv: Value, m: Value| -> bool {
            let Some(sh_inst) = self.inst(self.source(bv)) else {
                return false;
            };
            if sh_inst.name() == "s_lshl_b32"
                && let Fields::Sop { src: ssrc, .. } = &sh_inst.fields
                && let [one_op, Operand::Scalar { code: fc, dwords: 1 }] = ssrc.as_slice()
                && immediate(*one_op) == Some(1)
                && let Some(mut fv) = sh_inst.read(Reg::S(*fc))
            {
                // Unwrap optional `s_and_b32 x, 31` masking the shift count (redundant
                // with `s_lshl_b32`'s low-5-bit shift amount).
                if let Some(and_inst) = self.inst(self.source(fv))
                    && and_inst.name() == "s_and_b32"
                    && let Fields::Sop { src: asrc, .. } = &and_inst.fields
                {
                    match asrc.as_slice() {
                        [Operand::Scalar { code: xc, dwords: 1 }, k] if immediate(*k) == Some(31) => {
                            if let Some(xv) = and_inst.read(Reg::S(*xc)) {
                                fv = xv;
                            }
                        }
                        [k, Operand::Scalar { code: xc, dwords: 1 }] if immediate(*k) == Some(31) => {
                            if let Some(xv) = and_inst.read(Reg::S(*xc)) {
                                fv = xv;
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(ff_inst) = self.inst(self.source(fv))
                    && ff_inst.name() == "s_ff1_i32_b32"
                    && let [(Reg::S(_), ff_arg)] = ff_inst.reads.as_slice()
                {
                    return self.bitmask_source(*ff_arg) == m;
                }
            }
            false
        };
        match (inst.name(), src.as_slice()) {
            // `s_bitset0_b32 sdst, bit_idx` where `bit_idx = s_ff1_i32_b32(old_sdst)`.
            ("s_bitset0_b32", [Operand::Scalar { code: bcode, dwords: 1 }]) => {
                let Some(Operand::Scalar { code: dcode, dwords: 1 }) = dst else {
                    return false;
                };
                let (Some(old), Some(bit)) = (inst.read(Reg::S(*dcode)), inst.read(Reg::S(*bcode))) else {
                    return false;
                };
                let old_s = self.bitmask_source(old);
                if !reaches_phi(old) {
                    return false;
                }
                let Some(binst) = self.inst(self.source(bit)) else {
                    return false;
                };
                if binst.name() == "s_ff1_i32_b32"
                    && let [(Reg::S(_), ff_arg)] = binst.reads.as_slice()
                {
                    return self.bitmask_source(*ff_arg) == old_s;
                }
                false
            }
            // `s_lshr_b32 m, k` with literal `1 <= (k & 31) <= 31`.
            ("s_lshr_b32", [Operand::Scalar { code, dwords: 1 }, k]) => {
                let Some(sh) = immediate(*k) else { return false };
                if sh & 31 == 0 {
                    return false;
                }
                let Some(base) = inst.read(Reg::S(*code)) else { return false };
                reaches_phi(base)
            }
            // `s_and_b32 m, (m - 1)` (either operand order), or further masking of a drain.
            ("s_and_b32", [a, b]) => {
                let read_s = |op: Operand| match op {
                    Operand::Scalar { code, dwords: 1 } => inst.read(Reg::S(code)),
                    _ => None,
                };
                if let (Some(va), Some(vb)) = (read_s(*a), read_s(*b)) {
                    let is_dec_of = |dec_v: Value, m_v: Value| -> bool {
                        let m = self.source(m_v);
                        if !reaches_phi(m) {
                            return false;
                        }
                        let (from, by) = self.plus(dec_v);
                        from == m && by == u32::MAX
                    };
                    if is_dec_of(vb, va) || is_dec_of(va, vb) {
                        return true;
                    }
                    // Masking an already-drained value only clears more bits.
                    if self.is_bitmask_drain(va, target_phi, depth - 1)
                        || self.is_bitmask_drain(vb, target_phi, depth - 1)
                    {
                        return true;
                    }
                } else if let Some(va) = read_s(*a) {
                    return self.is_bitmask_drain(va, target_phi, depth - 1);
                } else if let Some(vb) = read_s(*b) {
                    return self.is_bitmask_drain(vb, target_phi, depth - 1);
                }
                false
            }
            // `s_andn2_b32 m, (1 << ff1(m))` clears the first set bit.
            ("s_andn2_b32", [Operand::Scalar { code: mc, dwords: 1 }, Operand::Scalar { code: bc, dwords: 1 }]) => {
                let (Some(mv), Some(bv)) = (inst.read(Reg::S(*mc)), inst.read(Reg::S(*bc))) else {
                    return false;
                };
                let m = self.bitmask_source(mv);
                if !reaches_phi(mv) {
                    return false;
                }
                is_one_shl_ff1_of(bv, m)
            }
            // `s_xor_b32 m, (1 << ff1(m))` (either operand order): directly on the
            // loop PHI (no recursion, since two consecutive XORs can turn `0` back
            // into `0x8000_0000` via `ff1(0) == -1`), clears the lowest set bit for
            // every `m != 0` (`<= 32` passes) and exits immediately on `m == 0`.
            ("s_xor_b32", [Operand::Scalar { code: c0, dwords: 1 }, Operand::Scalar { code: c1, dwords: 1 }]) => {
                let (Some(v0), Some(v1)) = (inst.read(Reg::S(*c0)), inst.read(Reg::S(*c1))) else {
                    return false;
                };
                let s0 = self.bitmask_source(v0);
                let s1 = self.bitmask_source(v1);
                (s0 == target_phi && is_one_shl_ff1_of(v1, s0))
                    || (s1 == target_phi && is_one_shl_ff1_of(v0, s1))
            }
            _ => false,
        }
    }

    fn counter_bounds(&self, header: usize, at: usize, tested: Value) -> Option<(u32, u32, u32)> {
        let h = &self.p.blocks[header];
        let (join, ahead) = self.plus(tested);
        let join = h.phis.iter().find(|f| f.value == join)?;
        if join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0);
        for (i, &arg) in join.args.iter().enumerate() {
            if i == at {
                let (from, by) = self.plus(arg);
                if from != join.value || by == 0 {
                    return None;
                }
                step = by;
            } else {
                let c = self.constant(arg)?;
                if start.is_some_and(|s| s != c) {
                    return None;
                }
                start = Some(c);
            }
        }
        Some((start?, step, ahead))
    }

    /// Checks whether a scalar conditional branch in `branch_blk` (where
    /// taking the branch stays in the loop iff `stay_when_taken`) bounds the
    /// loop at `header` whose sole back-edge sits at `h.preds[at]`.
    fn try_branch(
        &self,
        header: usize,
        at: usize,
        branch_blk: usize,
        stay_when_taken: bool,
    ) -> Option<u32> {
        let h = &self.p.blocks[header];
        let b = &self.p.blocks[branch_blk];
        let branch = b.insts.last()?;
        let on = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The loop stays while the compare/SCC gives this.
        let stays = on == stay_when_taken;
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        let scc_inst = self.inst(scc)?;

        // Unwrap a VGPR back-edge value written by an unguarded `v_mov_b32 v, s`
        // in `branch_blk` or `latch` (so every lane taking the back-edge gets
        // the exact drained scalar `s`).
        let latch = h.preds[at];
        let unwrap_back_scalar = |v: Value| -> Value {
            if let Some(&(db, di)) = self.made.get(&v)
                && (db == branch_blk || db == latch)
                && self.guards.is_some_and(|g| g[db][di].is_none())
            {
                let inst = &self.p.blocks[db].insts[di];
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(valu) = &inst.fields
                    && valu.neg == 0
                    && valu.abs == 0
                    && valu.neg_hi == 0
                    && valu.opsel == 0
                    && valu.opsel_hi == 0
                    && !valu.clamp
                    && valu.omod == 0
                    && valu.sdwa.is_none()
                    && valu.dpp.is_none()
                    && let [Operand::Scalar { code, dwords: 1 }] = valu.src.as_slice()
                    && let Some(sv) = inst.read(Reg::S(*code))
                {
                    return self.source(sv);
                }
            }
            self.source(v)
        };

        // 1. Implicit SCC from a draining scalar op (`s_and_b32`, `s_lshr_b32`,
        //    `s_andn2_b32`, `s_xor_b32`): SCC is `(result != 0)`, so `stays == true`
        //    loops while the drained bitmask is non-zero (`<= 32` passes).
        if stays
            && matches!(
                scc_inst.name(),
                "s_and_b32" | "s_lshr_b32" | "s_andn2_b32" | "s_xor_b32"
            )
            && let Some(&(_, dst_v)) = scc_inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
        {
            for phi in &h.phis {
                if phi.args.len() == h.preds.len()
                    && unwrap_back_scalar(phi.args[at]) == self.source(dst_v)
                    && self.is_bitmask_drain(dst_v, phi.value, 8)
                {
                    return Some(32);
                }
            }
        }

        let (rel, signed, lhs, rhs) = compare_any(scc_inst)?;

        // 2. Explicit compare against 0 on a draining bitmask (`m != 0` / `m >u 0`).
        if rhs == Ok(0) {
            let stays_while_nonzero = (matches!(rel, Rel::Ne) && stays)
                || (matches!(rel, Rel::Eq) && !stays)
                || (!signed && matches!(rel, Rel::Gt) && stays)
                || (!signed && matches!(rel, Rel::Le) && !stays);
            if stays_while_nonzero {
                let tested = self.bitmask_source(lhs);
                let tested_s = self.source(lhs);
                for phi in &h.phis {
                    if phi.args.len() != h.preds.len() {
                        continue;
                    }
                    let back_v = unwrap_back_scalar(phi.args[at]);
                    if (tested == phi.value || tested_s == back_v)
                        && self.is_bitmask_drain(back_v, phi.value, 8)
                    {
                        return Some(if tested == phi.value { 33 } else { 32 });
                    }
                }
            }
        }

        // Helper: check a counted induction variable `tested` against either an
        // exact constant `Ok(k)` or an upper-bounded scalar `Err(bound_v)`
        // (e.g. `s_min_u32` / `s_and_b32` with a literal).
        let check_counted = |tested: Value, rel: Rel, rhs: Result<u32, Value>| -> Option<u32> {
            let (mut c, step, ahead) = self.counter_bounds(header, at, tested)?;
            match rhs {
                Ok(k) => {
                    for n in 1..=FOLLOWED {
                        if holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                            return Some(n);
                        }
                        c = c.wrapping_add(step);
                    }
                    None
                }
                Err(bound_v) => {
                    let bound = self.upper_bound(bound_v, 8)?;
                    if signed && bound > i32::MAX as u32 {
                        return None;
                    }
                    // Monotonic upper-bounded exit: stays only while `val < bound`
                    // or `val <= bound`, so once `val` passes `bound`, EVERY runtime
                    // value in `0..=bound` exits the loop!
                    let stays_lt = (matches!(rel, Rel::Lt) && stays)
                        || (matches!(rel, Rel::Ge) && !stays);
                    let stays_le = (matches!(rel, Rel::Le) && stays)
                        || (matches!(rel, Rel::Gt) && !stays);
                    if !stays_lt && !stays_le {
                        return None;
                    }
                    let max_t = if signed { i32::MAX as u32 } else { u32::MAX };
                    if stays_le && bound == max_t {
                        return None;
                    }
                    for n in 1..=FOLLOWED {
                        if holds(rel, signed, c.wrapping_add(ahead), bound) != stays {
                            return Some(n);
                        }
                        c = c.wrapping_add(step);
                    }
                    None
                }
            }
        };

        // Try `(lhs, rel, rhs)`, and if `rhs` is also a scalar register try the
        // flipped direction `(rhs_v, flip(rel), Err(lhs))`.
        if let Some(n) = check_counted(lhs, rel, rhs) {
            return Some(n);
        }
        if let Err(rhs_v) = rhs {
            // Also check constant rhs via `constant(rhs_v)` (e.g. `s_mov_b32 s1, 16; s_cmp_lt_u32 s0, s1`).
            if let Some(k) = self.constant(rhs_v)
                && let Some(n) = check_counted(lhs, rel, Ok(k))
            {
                return Some(n);
            }
            if let Some(k) = self.constant(lhs)
                && let Some(n) = check_counted(rhs_v, flip(rel), Ok(k))
            {
                return Some(n);
            }
            if let Some(n) = check_counted(rhs_v, flip(rel), Err(lhs)) {
                return Some(n);
            }
        }
        None
    }

    /// The passes the loop at `header` makes each time it is entered, if it
    /// counts to a literal (the module's comment). `back` tells the
    /// header's predecessors that are back edges.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<u32> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (at, &latch) = latches.next()?;
        if latches.next().is_some() {
            return None;
        }
        // Bottom-tested loop: the latch branches back to `header` on a counted compare
        // or mask-terminated EXEC/SCC exit.
        if let Exit::Branch { taken, not_taken } = self.p.blocks[latch].exit
            && (taken == header) != (not_taken == header)
        {
            if let Some(n) = self.try_branch(header, at, latch, taken == header) {
                return Some(n);
            }
            if let Some(branch) = self.p.blocks[latch].insts.last()
                && let Some(n) = self.mask_terminated_passes(header, at, branch, taken == header)
            {
                return Some(n);
            }
        }
        // Compute the natural loop body once for trampoline bottom-test and top-test checks.
        if latch != header {
            let mut in_loop = vec![false; self.p.blocks.len()];
            in_loop[header] = true;
            in_loop[latch] = true;
            let mut stack = vec![latch];
            while let Some(cur) = stack.pop() {
                for &pr in &self.p.blocks[cur].preds {
                    if !in_loop[pr] {
                        in_loop[pr] = true;
                        stack.push(pr);
                    }
                }
            }
            // Bottom-tested loop with a single-predecessor `Jump(header)` trampoline latch.
            if self.p.blocks[latch].exit == Exit::Jump(header)
                && self.p.blocks[latch].preds.len() == 1
            {
                let pred = self.p.blocks[latch].preds[0];
                if pred != latch
                    && let Exit::Branch { taken, not_taken } = self.p.blocks[pred].exit
                    && (taken == latch) != (not_taken == latch)
                {
                    let other = if taken == latch { not_taken } else { taken };
                    if !in_loop[other]
                        && let Some(n) = self.try_branch(header, at, pred, taken == latch)
                    {
                        return Some(n);
                    }
                }
            }
            // Top-tested loop: `header` branches to an exit outside the natural loop
            // body while the latch jumps back unconditionally (or tests another break).
            if let Exit::Branch { taken, not_taken } = h.exit
                && in_loop[taken] != in_loop[not_taken]
            {
                return self.try_branch(header, at, header, in_loop[taken]);
            }
        }
        None
    }

    fn mask_terminated_passes(
        &self,
        header: usize,
        at: usize,
        branch: &Inst,
        taken_is_header: bool,
    ) -> Option<u32> {
        if !matches!(
            branch.name(),
            "s_cbranch_execnz" | "s_cbranch_execz" | "s_cbranch_scc0" | "s_cbranch_scc1"
        ) {
            return None;
        }
        let mut seen = Vec::new();
        let mut work: Vec<(Value, u8)> = branch.reads.iter().map(|&(_, v)| (v, 0)).collect();
        let mut cmps = Vec::new();
        while let Some((v, depth)) = work.pop() {
            if depth >= 32 || seen.contains(&v) {
                continue;
            }
            seen.push(v);
            let Some(inst) = self.inst(v) else { continue };
            if compare(inst).is_some()
                && let Some((_, scc_val)) = inst.writes.iter().find(|w| w.0 == Reg::Scc)
            {
                cmps.push((*scc_val, inst));
            }
            for &(_, r) in &inst.reads {
                work.push((r, depth + 1));
            }
        }
        for (cmp_scc, cmp_inst) in cmps {
            let Some((rel, signed, k, tested)) = compare(cmp_inst) else { continue };
            let Some((start, step, ahead)) = self.counter_bounds(header, at, tested) else {
                continue;
            };
            for stop_val in [true, false] {
                let eval = MaskEval {
                    counted: self,
                    cmp_scc,
                    stop_val,
                };
                if !eval.forces_exit(branch, taken_is_header) {
                    continue;
                }
                let mut c = start;
                for n in 1..=FOLLOWED {
                    if holds(rel, signed, c.wrapping_add(ahead), k) == stop_val {
                        return Some(n);
                    }
                    c = c.wrapping_add(step);
                }
                return None;
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskWord {
    Zero,
    AllOnes,
    Exact(Value),
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SccVal {
    Bool(bool),
    Unknown,
}

struct MaskEval<'a> {
    counted: &'a Counted<'a>,
    cmp_scc: Value,
    stop_val: bool,
}

impl<'a> MaskEval<'a> {
    fn forces_exit(&self, branch: &Inst, taken_is_header: bool) -> bool {
        match branch.name() {
            "s_cbranch_execnz" if taken_is_header => self.all_exec_zero(branch),
            "s_cbranch_execz" if !taken_is_header => self.all_exec_zero(branch),
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let stays = (branch.name() == "s_cbranch_scc1") == taken_is_header;
                branch
                    .reads
                    .iter()
                    .find(|r| r.0 == Reg::Scc)
                    .is_some_and(|&(_, scc)| self.eval_scc(scc, 0) == SccVal::Bool(!stays))
            }
            _ => false,
        }
    }

    fn all_exec_zero(&self, branch: &Inst) -> bool {
        let mut saw_lo = false;
        let mut saw_hi = false;
        for &(reg, val) in &branch.reads {
            if reg == Reg::S(crate::ir::EXEC) {
                saw_lo = true;
                if self.eval_value(val, 0) != MaskWord::Zero {
                    return false;
                }
            } else if reg == Reg::S(crate::ir::EXEC + 1) {
                saw_hi = true;
                if self.eval_value(val, 0) != MaskWord::Zero {
                    return false;
                }
            }
        }
        saw_lo && (!self.counted.p.wave64 || saw_hi)
    }

    fn eval_scc(&self, v: Value, depth: u8) -> SccVal {
        if v == self.cmp_scc {
            return SccVal::Bool(self.stop_val);
        }
        if depth >= 32 {
            return SccVal::Unknown;
        }
        let Some(inst) = self.counted.inst(v) else {
            return SccVal::Unknown;
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return SccVal::Unknown;
        };
        match inst.name() {
            "s_andn2_b64" if src.len() == 2 => {
                let z0 = self.eval_andn2(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero;
                let z1 = self.eval_andn2(inst, &src[0], &src[1], 1, depth + 1) == MaskWord::Zero;
                if z0 && z1 { SccVal::Bool(false) } else { SccVal::Unknown }
            }
            "s_andn2_b32" if src.len() == 2 => {
                if self.eval_andn2(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero {
                    SccVal::Bool(false)
                } else {
                    SccVal::Unknown
                }
            }
            "s_and_b64" if src.len() == 2 => {
                let z0 = self.eval_and(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero;
                let z1 = self.eval_and(inst, &src[0], &src[1], 1, depth + 1) == MaskWord::Zero;
                if z0 && z1 { SccVal::Bool(false) } else { SccVal::Unknown }
            }
            "s_and_b32" if src.len() == 2 => {
                if self.eval_and(inst, &src[0], &src[1], 0, depth + 1) == MaskWord::Zero {
                    SccVal::Bool(false)
                } else {
                    SccVal::Unknown
                }
            }
            _ => SccVal::Unknown,
        }
    }

    fn op_value(inst: &Inst, op: &Operand, half: u8) -> Option<Value> {
        match *op {
            Operand::Scalar { code, dwords } if half == 0 || dwords == 2 => {
                inst.read(Reg::S(code + half))
            }
            _ => None,
        }
    }

    fn eval_op(&self, inst: &Inst, op: &Operand, half: u8, depth: u8) -> MaskWord {
        if let Some(c) = immediate_half(*op, half) {
            return match c {
                0 => MaskWord::Zero,
                u32::MAX => MaskWord::AllOnes,
                _ => MaskWord::Unknown,
            };
        }
        let Some(v) = Self::op_value(inst, op, half) else {
            return MaskWord::Unknown;
        };
        self.eval_value(v, depth)
    }

    fn eval_value(&self, v: Value, depth: u8) -> MaskWord {
        if depth >= 32 {
            return MaskWord::Exact(v);
        }
        let Some(inst) = self.counted.inst(v) else {
            return MaskWord::Exact(v);
        };
        let Some(half) = inst
            .writes
            .iter()
            .position(|w| w.1 == v && matches!(w.0, Reg::S(_)))
            .map(|pos| pos as u8)
        else {
            return MaskWord::Exact(v);
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return MaskWord::Exact(v);
        };
        let half = match inst.name() {
            "s_mov_b32" | "s_cselect_b32" | "s_or_b32" | "s_and_b32" | "s_andn2_b32" => 0,
            _ => half.min(1),
        };
        match inst.name() {
            "s_mov_b32" | "s_mov_b64" if src.len() == 1 => {
                self.eval_op(inst, &src[0], half, depth + 1)
            }
            "s_cselect_b32" | "s_cselect_b64" if src.len() == 2 => {
                let Some(scc) = inst.reads.iter().find(|r| r.0 == Reg::Scc).map(|r| r.1) else {
                    return MaskWord::Exact(v);
                };
                match self.eval_scc(scc, depth + 1) {
                    SccVal::Bool(true) => self.eval_op(inst, &src[0], half, depth + 1),
                    SccVal::Bool(false) => self.eval_op(inst, &src[1], half, depth + 1),
                    SccVal::Unknown => MaskWord::Exact(v),
                }
            }
            "s_or_b32" | "s_or_b64" if src.len() == 2 => {
                let a = self.eval_op(inst, &src[0], half, depth + 1);
                let b = self.eval_op(inst, &src[1], half, depth + 1);
                match (a, b) {
                    (MaskWord::AllOnes, _) | (_, MaskWord::AllOnes) => MaskWord::AllOnes,
                    (MaskWord::Zero, x) | (x, MaskWord::Zero) => x,
                    _ => MaskWord::Exact(v),
                }
            }
            "s_and_b32" | "s_and_b64" if src.len() == 2 => {
                let res = self.eval_and(inst, &src[0], &src[1], half, depth + 1);
                if res == MaskWord::Unknown { MaskWord::Exact(v) } else { res }
            }
            "s_andn2_b32" | "s_andn2_b64" if src.len() == 2 => {
                let res = self.eval_andn2(inst, &src[0], &src[1], half, depth + 1);
                if res == MaskWord::Unknown { MaskWord::Exact(v) } else { res }
            }
            _ => MaskWord::Exact(v),
        }
    }

    fn eval_and(&self, inst: &Inst, a: &Operand, b: &Operand, half: u8, depth: u8) -> MaskWord {
        let va = self.eval_op(inst, a, half, depth);
        let vb = self.eval_op(inst, b, half, depth);
        match (va, vb) {
            (MaskWord::Zero, _) | (_, MaskWord::Zero) => MaskWord::Zero,
            (MaskWord::AllOnes, x) | (x, MaskWord::AllOnes) => x,
            _ => MaskWord::Unknown,
        }
    }

    fn eval_andn2(
        &self,
        inst: &Inst,
        src0: &Operand,
        src1: &Operand,
        half: u8,
        depth: u8,
    ) -> MaskWord {
        if self.eval_op(inst, src0, half, depth) == MaskWord::Zero
            || self.eval_op(inst, src1, half, depth) == MaskWord::AllOnes
        {
            return MaskWord::Zero;
        }
        if let Some(target) = Self::op_value(inst, src0, half)
            && self.covers_op(inst, src1, half, target, depth)
        {
            return MaskWord::Zero;
        }
        MaskWord::Unknown
    }

    fn covers_op(
        &self,
        inst: &Inst,
        op: &Operand,
        half: u8,
        target: Value,
        depth: u8,
    ) -> bool {
        if immediate_half(*op, half) == Some(u32::MAX) {
            return true;
        }
        let Some(v) = Self::op_value(inst, op, half) else {
            return false;
        };
        self.covers_val(v, target, depth)
    }

    fn covers_val(&self, expr: Value, target: Value, depth: u8) -> bool {
        if expr == target || self.eval_value(expr, depth) == MaskWord::AllOnes {
            return true;
        }
        if depth >= 32 {
            return false;
        }
        let Some(inst) = self.counted.inst(expr) else {
            return false;
        };
        let Some(half) = inst
            .writes
            .iter()
            .position(|w| w.1 == expr && matches!(w.0, Reg::S(_)))
            .map(|pos| pos as u8)
        else {
            return false;
        };
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let half = match inst.name() {
            "s_mov_b32" | "s_cselect_b32" | "s_or_b32" | "s_and_b32" => 0,
            _ => half.min(1),
        };
        match inst.name() {
            "s_mov_b32" | "s_mov_b64" if src.len() == 1 => {
                self.covers_op(inst, &src[0], half, target, depth + 1)
            }
            "s_cselect_b32" | "s_cselect_b64" if src.len() == 2 => {
                let Some(scc) = inst.reads.iter().find(|r| r.0 == Reg::Scc).map(|r| r.1) else {
                    return false;
                };
                match self.eval_scc(scc, depth + 1) {
                    SccVal::Bool(true) => self.covers_op(inst, &src[0], half, target, depth + 1),
                    SccVal::Bool(false) => self.covers_op(inst, &src[1], half, target, depth + 1),
                    SccVal::Unknown => false,
                }
            }
            "s_or_b32" | "s_or_b64" if src.len() == 2 => {
                self.covers_op(inst, &src[0], half, target, depth + 1)
                    || self.covers_op(inst, &src[1], half, target, depth + 1)
            }
            "s_and_b32" | "s_and_b64" if src.len() == 2 => {
                self.covers_op(inst, &src[0], half, target, depth + 1)
                    && self.covers_op(inst, &src[1], half, target, depth + 1)
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    const S_ENDPGM: u32 = 0xBF81_0000;
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }
    const fn s_add_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
    }
    const fn s_cmp_u32(op: u32, src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | op << 16 | (src1 as u32) << 8 | src0 as u32
    }
    const fn s_branch(rel: i16) -> u32 {
        0xBF80_0000 | 0x02 << 16 | (rel as u16) as u32
    }
    const fn s_cbranch_scc0(rel: i16) -> u32 {
        0xBF80_0000 | 0x04 << 16 | (rel as u16) as u32
    }
    const fn s_cbranch_scc1(rel: i16) -> u32 {
        0xBF80_0000 | 0x05 << 16 | (rel as u16) as u32
    }

    fn header_passes(words: &[u32]) -> Option<u32> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 4).expect("ir::build");
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            rpo[b] = i;
        }
        let counted = Counted::new(&p, None);
        for &b in &order {
            let back = |q: usize| rpo[q] != usize::MAX && rpo[b] <= rpo[q];
            if p.blocks[b].preds.iter().any(|&q| back(q)) {
                return counted.passes(b, back);
            }
        }
        panic!("expected a loop header in test program");
    }

    #[test]
    fn top_tested_scalar_loop_is_counted() {
        let words = [
            s_mov_b32(0, 128),        // 0: s0 = 0
            s_cmp_u32(0x09, 0, 136),  // 1: s0 >= 8
            s_cbranch_scc1(2),        // 2: if scc1 -> 5 (exit)
            s_add_u32(0, 0, 129),     // 3: s0 += 1
            s_branch(-4),             // 4: -> 1 (header)
            S_ENDPGM,                 // 5: exit
        ];
        assert_eq!(header_passes(&words), Some(9));
    }

    #[test]
    fn flipped_constant_first_compare_is_counted_bottom_and_top() {
        let bottom = [
            s_mov_b32(0, 128),
            s_add_u32(0, 0, 129),
            s_cmp_u32(0x08, 136, 0),
            s_cbranch_scc1(-3),
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&bottom), Some(8));

        let top = [
            s_mov_b32(0, 128),
            s_cmp_u32(0x08, 136, 0),
            s_cbranch_scc0(2),
            s_add_u32(0, 0, 129),
            s_branch(-4),
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&top), Some(9));
    }

    #[test]
    fn data_dependent_top_tested_loop_stays_uncounted() {
        let words = [
            s_mov_b32(0, 128),
            s_cmp_u32(0x09, 0, 1),
            s_cbranch_scc1(2),
            s_add_u32(0, 0, 129),
            s_branch(-4),
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&words), None);
    }

    const fn sop2(op: u32, sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | op << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
    }
    const fn sop1(op: u32, sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | op << 8 | src0 as u32
    }

    #[test]
    fn bitmask_drain_loops_are_counted_within_32() {
        // 1. `s_ff1_i32_b32` + `s_bitset0_b32` + `s_cmp_lg_u32 m, 0` (bottom-tested).
        let ff1_bitset0 = [
            s_mov_b32(0, 2),           // 0: s0 = s2 (entry prologue)
            sop1(0x13, 1, 0),          // 1: s1 = s_ff1_i32_b32 s0
            sop1(0x1b, 0, 1),          // 2: s0 = s_bitset0_b32 s0, s1
            s_cmp_u32(0x07, 0, 128),   // 3: s_cmp_lg_u32 s0, 0
            s_cbranch_scc1(-4),        // 4: if s0 != 0 -> 1
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&ff1_bitset0), Some(32));

        // 2. Kernighan `m = m & (m - 1)` using implicit SCC from `s_and_b32`.
        let kernighan = [
            s_mov_b32(0, 2),           // 0: s0 = s2
            sop2(0x01, 1, 0, 129),     // 1: s1 = s_sub_u32 s0, 1
            sop2(0x0e, 0, 0, 1),       // 2: s0 = s_and_b32 s0, s1 (sets SCC = s0 != 0)
            s_cbranch_scc1(-3),        // 3: if s0 != 0 -> 1
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&kernighan), Some(32));

        // 3. `m >>= 1` using implicit SCC from `s_lshr_b32`.
        let shift_drain = [
            s_mov_b32(0, 2),           // 0: s0 = s2
            sop2(0x20, 0, 0, 129),     // 1: s0 = s_lshr_b32 s0, 1 (sets SCC = s0 != 0)
            s_cbranch_scc1(-2),        // 2: if s0 != 0 -> 1
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&shift_drain), Some(32));

        // 4. Top-tested `s_cmp_eq_u32 m, 0` + `s_ff1_i32_b32` + `s_bitset0_b32`.
        let top_drain = [
            s_mov_b32(0, 2),           // 0: s0 = s2
            s_cmp_u32(0x06, 0, 128),   // 1: s0 == 0?
            s_cbranch_scc1(3),         // 2: if == 0 -> exit (6)
            sop1(0x13, 1, 0),          // 3: s1 = s_ff1_i32_b32 s0
            sop1(0x1b, 0, 1),          // 4: s0 = s_bitset0_b32 s0, s1
            s_branch(-5),              // 5: -> 1
            S_ENDPGM,                  // 6: exit
        ];
        assert_eq!(header_passes(&top_drain), Some(33));
    }

    #[test]
    fn literal_clamped_and_masked_bounds_are_counted() {
        // 1. `s1 = s_min_u32 s2, 16; for (s0 = 0; s0 < s1; s0++)` (top-tested).
        let min_clamped = [
            sop2(0x07, 1, 2, 128 + 16), // 0: s1 = s_min_u32 s2, 16
            s_mov_b32(0, 128),          // 1: s0 = 0
            s_cmp_u32(0x09, 0, 1),      // 2: s0 >= s1
            s_cbranch_scc1(2),          // 3: if s0 >= s1 -> exit
            s_add_u32(0, 0, 129),       // 4: s0 += 1
            s_branch(-4),               // 5: -> 2
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&min_clamped), Some(17));

        // 2. `s1 = s_and_b32 s2, 31; do { s0++; } while (s0 < s1)` (bottom-tested).
        let and_masked = [
            sop2(0x0e, 1, 2, 128 + 31), // 0: s1 = s_and_b32 s2, 31
            s_mov_b32(0, 128),          // 1: s0 = 0
            s_add_u32(0, 0, 129),       // 2: s0 += 1
            s_cmp_u32(0x0a, 0, 1),      // 3: s0 < s1
            s_cbranch_scc1(-3),         // 4: if s0 < s1 -> 2
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&and_masked), Some(31));

        // 3. NEGATIVE: `!=` against an upper-bounded register can skip over the bound -> uncounted!
        let ne_unsafe = [
            sop2(0x07, 1, 2, 128 + 16), // 0: s1 = s_min_u32 s2, 16
            s_mov_b32(0, 128),          // 1: s0 = 0
            s_add_u32(0, 0, 128 + 2),   // 2: s0 += 2
            s_cmp_u32(0x07, 0, 1),      // 3: s0 != s1
            s_cbranch_scc1(-3),         // 4: if s0 != s1 -> 2
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&ne_unsafe), None);
    }

    const fn vop1(op: u32, vdst: u8, src0: u16) -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0 as u32
    }

    #[test]
    fn bitmask_drain_xor_readfirstlane_and_trampoline_latch() {
        // 1. `s_xor_b32 m, (1 << (s_ff1_i32_b32(m) & 31))` with a trampoline Jump latch.
        let xor_tramp = [
            s_mov_b32(0, 2),                // 0: s0 = s2
            sop1(0x13, 1, 0),               // 1: s1 = s_ff1_i32_b32 s0
            sop2(0x0e, 1, 1, 128 + 31),     // 2: s1 = s_and_b32 s1, 31
            sop2(0x1e, 1, 129, 1),          // 3: s1 = s_lshl_b32 1, s1
            sop2(0x12, 0, 0, 1),            // 4: s0 = s_xor_b32 s0, s1 (sets SCC = s0 != 0)
            s_cbranch_scc0(1),              // 5: if s0 == 0 -> exit (7)
            s_branch(-6),                   // 6: trampoline -> header (1)
            S_ENDPGM,                       // 7: exit
        ];
        assert_eq!(header_passes(&xor_tramp), Some(32));

        // 2. `v_readfirstlane_b32` scalarizing a VGPR bitmask updated via unguarded `v_mov_b32`.
        let rfl_drain = [
            vop1(0x001, 4, 2),              // 0: v4 = v_mov_b32 s2
            vop1(0x002, 0, 256 + 4),        // 1: s0 = v_readfirstlane_b32 v4
            sop1(0x13, 1, 0),               // 2: s1 = s_ff1_i32_b32 s0
            sop2(0x1e, 1, 129, 1),          // 3: s1 = s_lshl_b32 1, s1
            sop2(0x12, 0, 0, 1),            // 4: s0 = s_xor_b32 s0, s1 (sets SCC = s0 != 0)
            vop1(0x001, 4, 0),              // 5: v4 = v_mov_b32 s0 (unguarded)
            s_cbranch_scc0(1),              // 6: if s0 == 0 -> exit (8)
            s_branch(-7),                   // 7: trampoline -> header (1)
            S_ENDPGM,                       // 8: exit
        ];
        let code: Vec<u8> = rfl_drain.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 8).expect("ir::build");
        let st = crate::structure::structure(&p).expect("structure");
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            rpo[b] = i;
        }
        let counted = Counted::new(&p, Some(&st.guards));
        let hdr = order
            .iter()
            .copied()
            .find(|&b| p.blocks[b].preds.iter().any(|&q| rpo[q] != usize::MAX && rpo[b] <= rpo[q]))
            .expect("loop header");
        assert_eq!(
            counted.passes(hdr, |q| rpo[q] != usize::MAX && rpo[hdr] <= rpo[q]),
            Some(32),
            "v_readfirstlane_b32 + s_xor_b32 bitmask drain must be proved <= 32"
        );

        // 3. NEGATIVE: `s_flbit_i32_b32` (leading-zero count, NOT bit index!) must stay uncounted!
        let flbit_unsafe = [
            s_mov_b32(0, 2),                // 0: s0 = s2
            sop1(0x16, 1, 0),               // 1: s1 = s_flbit_i32_b32 s0
            sop1(0x1b, 0, 1),               // 2: s0 = s_bitset0_b32 s0, s1
            s_cmp_u32(0x07, 0, 128),        // 3: s_cmp_lg_u32 s0, 0
            s_cbranch_scc1(-4),             // 4: if s0 != 0 -> 1
            S_ENDPGM,
        ];
        assert_eq!(header_passes(&flbit_unsafe), None);
    }

    fn counted_passes_for(words: &[u32], wave64: bool) -> Option<u32> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = crate::ir::build(&bytes, wave64, 8).expect("valid GFX10 test program");
        let c = Counted::new(&p, None);
        let mut rpo = Vec::new();
        let mut seen = vec![false; p.blocks.len()];
        fn dfs(p: &Program, b: usize, seen: &mut [bool], out: &mut Vec<usize>) {
            if seen[b] {
                return;
            }
            seen[b] = true;
            match p.blocks[b].exit {
                Exit::Jump(t) => dfs(p, t, seen, out),
                Exit::Branch { taken, not_taken } => {
                    dfs(p, taken, seen, out);
                    dfs(p, not_taken, seen, out);
                }
                _ => {}
            }
            out.push(b);
        }
        dfs(&p, 0, &mut seen, &mut rpo);
        rpo.reverse();
        let mut pos = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in rpo.iter().enumerate() {
            pos[b] = i;
        }
        for &b in &rpo {
            let back = |q: usize| pos[q] != usize::MAX && pos[b] <= pos[q];
            if p.blocks[b].preds.iter().any(|&q| back(q)) {
                return c.passes(b, back);
            }
        }
        None
    }

    #[test]
    fn wave64_mask_terminated_10k_march_with_cselect_andn2_is_counted() {
        // s_mov_b32 s77, 0
        // header:
        //   s_addk_i32 s77, 1
        //   s_cmpk_gt_i32 s77, 0x270f
        //   s_cselect_b64 s[78:79], -1, 0
        //   s_or_b64 s[78:79], s[78:79], s[76:77]
        //   s_andn2_b64 exec, exec, s[78:79]
        //   s_cbranch_execnz header
        //   s_endpgm
        // Use s10 (counter), s[12:13] (early exit mask), s[14:15] (combined mask)
        // s_mov_b32 s10, 0: SOP1: 0xBE80_0000 | (10 << 16) | (0 << 8) | 0x80 = 0xBE8A_0380
        // s_addk_i32 s10, 1: SOPK(0x0F): 0xB000_0000 | (0x0F << 23) | (10 << 16) | 1 = 0xB78A_0001
        // s_cmpk_gt_i32 s10, 0x270f: SOPK(0x05): 0xB000_0000 | (0x05 << 23) | (10 << 16) | 0x270f = 0xB28A_270F
        // s_cselect_b64 s[14:15], -1, 0: SOP2(0x0B): 0x8000_0000 | (0x0B << 23) | (14 << 16) | (0x80 << 8) | 0xC1 = 0x858E_80C1
        // s_or_b64 s[14:15], s[14:15], s[12:13]: SOP2(0x11): 0x8000_0000 | (0x11 << 23) | (14 << 16) | (12 << 8) | 14 = 0x888E_0C0E
        // s_andn2_b64 exec, exec, s[14:15]: SOP2(0x15): 0x8000_0000 | (0x15 << 23) | (126 << 16) | (14 << 8) | 126 = 0x8AFE_0E7E
        // s_cbranch_execnz -6: SOPP(0x09): 0xBF89_FFFA
        // s_endpgm: 0xBF81_0000
        let prog = [
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xB78A_0001, // s_addk_i32 s10, 1
            0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
            0x858E_80C1, // s_cselect_b64 s[14:15], -1, 0
            0x888E_0C0E, // s_or_b64 s[14:15], s[14:15], s[12:13]
            0x8AFE_0E7E, // s_andn2_b64 exec, exec, s[14:15]
            0xBF89_FFFA, // s_cbranch_execnz -6 (target = 1)
            0xBF81_0000, // s_endpgm
        ];
        assert_eq!(counted_passes_for(&prog, true), Some(10_000));
    }

    #[test]
    fn wave64_literal_u32_max_in_64bit_mask_does_not_cover_high_half() {
        // Operand::Literal(u32::MAX) zero-extends to 0x0000_0000_FFFF_FFFF in a 64-bit
        // scalar op, so it must NOT be treated as all-ones in the high half (s15).
        let prog = [
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xB78A_0001, // s_addk_i32 s10, 1
            0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
            0x858E_80FF, // s_cselect_b64 s[14:15], literal, 0
            0xFFFF_FFFF, // literal = u32::MAX (hi half = 0)
            0x8AFE_0E7E, // s_andn2_b64 exec, exec, s[14:15]
            0xBF89_FFFA, // s_cbranch_execnz -6 (target = 1)
            0xBF81_0000, // s_endpgm
        ];
        assert_eq!(counted_passes_for(&prog, true), None);
    }

    #[test]
    fn wave64_early_exit_chained_exec_cselect_is_counted() {
        // Early exit narrows exec: s_andn2_b64 exec, exec, s[12:13]
        // Then counter checks: s_cselect_b64 s[14:15], exec, 0
        // Then s_andn2_b64 exec, exec, s[14:15]; s_cbranch_execnz header
        let prog = [
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xB78A_0001, // s_addk_i32 s10, 1
            0x8AFE_0C7E, // s_andn2_b64 exec, exec, s[12:13]
            0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
            0x858E_807E, // s_cselect_b64 s[14:15], exec, 0
            0x8AFE_0E7E, // s_andn2_b64 exec, exec, s[14:15]
            0xBF89_FFFA, // s_cbranch_execnz -6 (target = 1)
            0xBF81_0000, // s_endpgm
        ];
        assert_eq!(counted_passes_for(&prog, true), Some(10_000));
    }

    #[test]
    fn asymmetric_andn2_or_exec_y_minus_exec_stays_uncounted() {
        // (exec | s[12:13]) & ~exec is NOT guaranteed zero!
        let prog = [
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xB78A_0001, // s_addk_i32 s10, 1
            0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
            0x858E_807E, // s_cselect_b64 s[14:15], exec, 0
            0x888E_0C0E, // s_or_b64 s[14:15], s[14:15], s[12:13]
            0x8AFE_7E0E, // s_andn2_b64 exec, s[14:15], exec  (wrong operand order!)
            0xBF89_FFFA, // s_cbranch_execnz -6 (target = 1)
            0xBF81_0000, // s_endpgm
        ];
        assert_eq!(counted_passes_for(&prog, true), None);
    }

    #[test]
    fn wave64_partial_32bit_exec_clear_stays_uncounted() {
        // Clearing only exec_lo (s_andn2_b32) leaves exec_hi non-zero on Wave64.
        let prog = [
            0xBE8A_0380, // s_mov_b32 s10, 0
            0xB78A_0001, // s_addk_i32 s10, 1
            0xB28A_270F, // s_cmpk_gt_i32 s10, 0x270f
            0x850E_80C1, // s_cselect_b32 s14, -1, 0
            0x8A7E_0E7E, // s_andn2_b32 exec_lo, exec_lo, s14
            0xBF89_FFFB, // s_cbranch_execnz -5 (target = 1)
            0xBF81_0000, // s_endpgm
        ];
        assert_eq!(counted_passes_for(&prog, true), None);
    }
}
