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

use std::collections::HashMap;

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

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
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
    let (rel, k) = match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => (
            rel,
            if signed {
                *k as i16 as i32 as u32
            } else {
                u32::from(*k)
            },
        ),
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) => (rel, immediate(*k)?),
        (false, [k, Operand::Scalar { dwords: 1, .. }], _) => (flip(rel), immediate(*k)?),
        _ => return None,
    };
    let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
    Some((rel, signed, k, *v))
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
    made: HashMap<Value, (usize, usize)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program) -> Self {
        let mut made = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, made }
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
        // The loop stays while the compare gives this.
        let stays = on == stay_when_taken;
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        let (rel, signed, k, tested) = compare(self.inst(scc)?)?;
        // The join the test reads, and what the back edge gives it.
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
        let mut c = start?;
        for n in 1..=FOLLOWED {
            if holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                return Some(n);
            }
            c = c.wrapping_add(step);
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
        // Bottom-tested loop: the latch branches back to `header` on a counted compare.
        if let Exit::Branch { taken, not_taken } = self.p.blocks[latch].exit
            && (taken == header) != (not_taken == header)
            && let Some(n) = self.try_branch(header, at, latch, taken == header)
        {
            return Some(n);
        }
        // Top-tested loop: `header` branches to an exit outside the natural loop
        // body while the latch jumps back unconditionally (or tests another break).
        if latch != header
            && let Exit::Branch { taken, not_taken } = h.exit
        {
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
            if in_loop[taken] != in_loop[not_taken] {
                return self.try_branch(header, at, header, in_loop[taken]);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::Counted;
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
        let counted = Counted::new(&p);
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
}
