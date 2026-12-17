//! Control-flow unaware common subexpression elimination. Useful for applying to structured
//! control flow representation that can't lower (i.e. for C++). May also be useful as a quick
//! "first-pass" to reduce the graph complexity before lowering to a CFG.
//!
//! Uses a scoped model where expressions are never hoisted, but fully redundant expressions are
//! eliminated. Only works for single-block regions, and will return an error if there are any
//! multi-block regions. The logic isn't complex enough to handle them properly.

use alloc::string::{String, ToString};
use core::fmt::{self, Formatter};
use core::hash::{Hash, Hasher};
use itertools::Itertools;

use cubecl_ir::{
    interfaces::{memory_slot::MemoryValue, side_effects::MemoryEffectsOp},
    prelude::{Rewriter as _, *},
};
use derive_more::{Eq, PartialEq};
use pliron::{
    attribute::AttributeDict,
    graph::ControlFlowGraph,
    irbuild::listener::DummyListener,
    linked_list::ContainsLinkedList,
    op::OpId,
    opts::dce::SideEffects,
    printable::{Printable, State},
    verify_err,
};
use thiserror::Error;

use crate::{
    analyses::{alias_analysis::default_memory_ssa, memory_ssa::MemorySSA},
    scoped_map::ScopedMap,
};

#[derive(Clone, PartialEq, Eq)]
struct ExpressionKey {
    op_id: OpId,
    operands: Vec<Value>,
    attributes: AttributeDict,
    result_types: Vec<TypeHandle>,
    mem_value: Option<MemoryValue>,
}

impl Hash for ExpressionKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.op_id.hash(state);
        self.operands.hash(state);
        self.attributes.hash(state);
        self.result_types.hash(state);
        self.mem_value.hash(state);
    }
}

impl ExpressionKey {
    pub fn new(ctx: &Context, op: Ptr<Operation>, mem_value: Option<MemoryValue>) -> Self {
        let op_id = op.dyn_op(ctx).get_opid();
        let operands = op.operands(ctx);
        let attributes = op.deref(ctx).attributes.clone_skip_outlined(ctx);
        let result_types = op.deref(ctx).result_types().collect();
        Self {
            op_id,
            operands,
            attributes,
            result_types,
            mem_value,
        }
    }
}

impl Printable for ExpressionKey {
    fn fmt(&self, ctx: &Context, _state: &State, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "expression<{}, operands: [{}], attributes: [{}]>",
            self.op_id.disp(ctx),
            self.operands.iter().map(|it| it.disp(ctx)).join(", "),
            self.attributes.disp(ctx)
        )
    }
}

type Expressions = ScopedMap<ExpressionKey, Ptr<Operation>>;
type Rewriter = IRRewriter<DummyListener>;

#[derive(Error, Debug)]
pub enum SimpleCSEError {
    #[error("Encountered multi-block region op {_0}. This is not supported for simple CSE.")]
    MultiBlockRegion(String),
}

#[derive(Default)]
pub struct SimpleCSEPass {
    with_memory_ssa: bool,
}

impl SimpleCSEPass {
    /// Run without `MemorySSA`, should be used before [`Mem2Reg`](crate::passes::mem2reg::Mem2RegPass)
    /// if the pass is run again afterwards.
    pub fn without_memory() -> Self {
        Self {
            with_memory_ssa: false,
        }
    }

    /// Run with `MemorySSA`, should be run after [`Mem2Reg`](crate::passes::mem2reg::Mem2RegPass)
    /// to eliminate local loads/stores if there are multiple runs, and should always be used if
    /// the pass is only run once.
    pub fn with_memory() -> Self {
        Self {
            with_memory_ssa: true,
        }
    }
}

#[pass_name]
impl Pass for SimpleCSEPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut res = PassResult::default();
        let mut rewriter = Rewriter::default();
        let mut expressions = ScopedMap::new();

        if self.with_memory_ssa {
            let mut memory_ssa = default_memory_ssa(ctx, op, analyses)?;
            res.ir_changed |= cse_op(ctx, op, &mut rewriter, &mut expressions, &mut memory_ssa)?;
        } else {
            let mut memory_ssa = MemorySSA::empty(op);
            res.ir_changed |= cse_op(ctx, op, &mut rewriter, &mut expressions, &mut memory_ssa)?;
        }

        Ok(res)
    }
}

fn cse_op(
    ctx: &mut Context,
    op: Ptr<Operation>,
    rewriter: &mut Rewriter,
    expressions: &mut Expressions,
    memory_ssa: &mut MemorySSA,
) -> Result<IRStatus> {
    if let Ok(mem_value) = can_eliminate(ctx, op, memory_ssa) {
        let key = ExpressionKey::new(ctx, op, mem_value);
        if let Some(existing) = expressions.get(&key) {
            rewriter.replace_operation(ctx, op, *existing);
            return Ok(IRStatus::Changed);
        } else {
            expressions.insert(key, op);
            return Ok(IRStatus::Unchanged);
        }
    }

    let mut status = IRStatus::Unchanged;
    let regions = op.deref(ctx).regions().collect::<Vec<_>>();
    for region in regions {
        if region.deref(ctx).iter(ctx).count() > 1 {
            verify_err!(
                op.deref(ctx).loc(),
                SimpleCSEError::MultiBlockRegion(op.disp(ctx).to_string())
            )?;
        }
        expressions.push_scope();

        let block = region.entry_node(ctx).unwrap();
        let ops = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
        for op in ops {
            status |= cse_op(ctx, op, rewriter, expressions, memory_ssa)?;
        }

        expressions.pop_scope();
    }
    Ok(status)
}

fn can_eliminate(
    ctx: &Context,
    op: Ptr<Operation>,
    memory_ssa: &mut MemorySSA,
) -> core::result::Result<Option<MemoryValue>, ()> {
    if op.deref(ctx).num_regions() > 0 {
        return Err(());
    }
    let dyn_op = op.dyn_op(ctx);
    if op_cast::<dyn SideEffects>(&*dyn_op).is_none_or(|effects| effects.has_side_effects(ctx)) {
        return Err(());
    }
    let Some(effects) = op_cast::<dyn MemoryEffectsOp>(&*dyn_op) else {
        return Err(());
    };
    if effects.has_effects(ctx) {
        match memory_ssa.optimized_use(ctx, op) {
            Some(value) => Ok(Some(value)),
            None => Err(()),
        }
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::sccp::SCCPPass;
    use alloc::boxed::Box;
    use cubecl_ir::{
        attributes::FloatAttr,
        dialect::{
            branch::ReturnOp,
            general::{FloatOverflowPolicyAttr, FpCastOp},
        },
        rewrite::SimplifyOpsPass,
        types::{
            FloatOverflowPolicy,
            scalar::{Float8E5M2Type, Float32Type},
        },
    };
    use pliron::{
        builtin::{
            ops::{ConstantOp, FuncOp},
            types::FunctionType,
        },
        identifier::Identifier,
        pass::AnalysisManager,
        pass::Pass,
    };

    #[test]
    fn cse_separates_distinct_fp_cast_policies_and_merges_identical_ones() -> Result<()> {
        let mut ctx = Context::new();
        let f32_ty = Float32Type::get(&ctx).to_handle();
        let e5m2_ty = Float8E5M2Type::get(&ctx).to_handle();
        let func_ty = FunctionType::get(&ctx, vec![f32_ty], vec![]);
        let func = FuncOp::new(&mut ctx, Identifier::try_from("fp_cse").unwrap(), func_ty);
        let entry = func.get_entry_block(&ctx);
        let arg = entry.deref(&ctx).get_argument(0);

        let sat1 = FpCastOp::new(&mut ctx, e5m2_ty, arg, FloatOverflowPolicy::SaturateFinite);
        let inf1 = FpCastOp::new(&mut ctx, e5m2_ty, arg, FloatOverflowPolicy::OverflowToInf);
        let sat2 = FpCastOp::new(&mut ctx, e5m2_ty, arg, FloatOverflowPolicy::SaturateFinite);
        let inf2 = FpCastOp::new(&mut ctx, e5m2_ty, arg, FloatOverflowPolicy::OverflowToInf);
        // Decode chains (lossy f32 -> e5m2 -> f32) must NOT be collapsed by SimplifyOpsPass.
        let sat2_res = sat2.get_result(&ctx);
        let dec_sat = FpCastOp::new(
            &mut ctx,
            f32_ty,
            sat2_res,
            FloatOverflowPolicy::DecodePreserve,
        );
        let inf2_res = inf2.get_result(&ctx);
        let dec_inf = FpCastOp::new(
            &mut ctx,
            f32_ty,
            inf2_res,
            FloatOverflowPolicy::DecodePreserve,
        );
        let ret = ReturnOp::new(&mut ctx);

        for op in [
            sat1.get_operation(),
            inf1.get_operation(),
            sat2.get_operation(),
            inf2.get_operation(),
            dec_sat.get_operation(),
            dec_inf.get_operation(),
            ret.get_operation(),
        ] {
            op.insert_at_back(entry, &ctx);
        }

        let mut analyses = AnalysisManager::default();
        SimpleCSEPass::without_memory().run(func.get_operation(), &mut ctx, &mut analyses)?;
        SimplifyOpsPass::default().run(func.get_operation(), &mut ctx, &mut analyses)?;

        let remaining_fp_casts: Vec<FpCastOp> = entry
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| op.as_op::<FpCastOp>(&ctx))
            .collect();
        // Exactly 4 remain: 1 SaturateFinite encode, 1 OverflowToInf encode, and 2 distinct decodes.
        assert_eq!(remaining_fp_casts.len(), 4);
        assert_eq!(
            remaining_fp_casts[0].overflow(&ctx).0,
            FloatOverflowPolicy::SaturateFinite
        );
        assert_eq!(
            remaining_fp_casts[1].overflow(&ctx).0,
            FloatOverflowPolicy::OverflowToInf
        );
        assert_eq!(
            dec_sat.input(&ctx),
            sat1.get_result(&ctx),
            "sat2 should have been CSE'd into sat1"
        );
        assert_eq!(
            dec_inf.input(&ctx),
            inf1.get_result(&ctx),
            "inf2 should have been CSE'd into inf1"
        );
        assert_ne!(dec_sat.input(&ctx), dec_inf.input(&ctx));
        Ok(())
    }

    #[test]
    fn sccp_folds_distinct_fp_cast_policies_to_distinct_bytes() -> Result<()> {
        use cubecl_ir::{AddressSpace, dialect::memory::StoreOp, types::PointerType};

        let mut ctx = Context::new();
        let e5m2_ty = Float8E5M2Type::get(&ctx).to_handle();
        let ptr_ty = PointerType::get(&ctx, e5m2_ty, AddressSpace::Global(0)).to_handle();
        let func_ty = FunctionType::get(&ctx, vec![ptr_ty, ptr_ty], vec![]);
        let func = FuncOp::new(&mut ctx, Identifier::try_from("fp_sccp").unwrap(), func_ty);
        let entry = func.get_entry_block(&ctx);
        let ptr_sat = entry.deref(&ctx).get_argument(0);
        let ptr_inf = entry.deref(&ctx).get_argument(1);

        let c_attr = FloatAttr::from_f32_bits(&ctx, 0x4770_0000);
        let c_61440 = ConstantOp::new(&mut ctx, Box::new(c_attr));
        let c_val = c_61440.get_result(&ctx);
        let sat = FpCastOp::new(
            &mut ctx,
            e5m2_ty,
            c_val,
            FloatOverflowPolicyAttr::new(FloatOverflowPolicy::SaturateFinite),
        );
        let sat_res = sat.get_result(&ctx);
        let inf = FpCastOp::new(
            &mut ctx,
            e5m2_ty,
            c_val,
            FloatOverflowPolicyAttr::new(FloatOverflowPolicy::OverflowToInf),
        );
        let inf_res = inf.get_result(&ctx);
        let store_sat = StoreOp::new(&mut ctx, ptr_sat, sat_res);
        let store_inf = StoreOp::new(&mut ctx, ptr_inf, inf_res);
        let ret = ReturnOp::new(&mut ctx);
        for op in [
            c_61440.get_operation(),
            sat.get_operation(),
            inf.get_operation(),
            store_sat.get_operation(),
            store_inf.get_operation(),
            ret.get_operation(),
        ] {
            op.insert_at_back(entry, &ctx);
        }

        let mut analyses = AnalysisManager::default();
        SCCPPass.run(func.get_operation(), &mut ctx, &mut analyses)?;

        let stored_bits: Vec<u128> = entry
            .deref(&ctx)
            .iter(&ctx)
            .filter_map(|op| op.as_op::<StoreOp>(&ctx))
            .map(|store| {
                let def = store.value(&ctx).defining_op().unwrap();
                let c = def.as_op::<ConstantOp>(&ctx).expect("folded to ConstantOp");
                let attr = c.get_attr_builtin_constant_value(&ctx).unwrap();
                attr.downcast_ref::<FloatAttr>().unwrap().val.to_bits()
            })
            .collect();
        assert_eq!(stored_bits, vec![0x7b, 0x7c]);
        Ok(())
    }

    #[test]
    fn sccp_declines_fp8_nan_decode_folding_including_decode_encode_chains() -> Result<()> {
        use cubecl_ir::{
            AddressSpace,
            dialect::memory::StoreOp,
            types::{Fp8Format, PointerType, scalar::Float8E4M3Type},
        };

        let mut ctx = Context::new();
        let f32_ty = Float32Type::get(&ctx).to_handle();
        let e4m3_ty = Float8E4M3Type::get(&ctx).to_handle();
        let ptr_f32 = PointerType::get(&ctx, f32_ty, AddressSpace::Global(0)).to_handle();
        let ptr_e4m3 = PointerType::get(&ctx, e4m3_ty, AddressSpace::Global(0)).to_handle();
        let func_ty = FunctionType::get(&ctx, vec![ptr_f32, ptr_f32, ptr_e4m3, ptr_e4m3], vec![]);
        let func = FuncOp::new(
            &mut ctx,
            Identifier::try_from("fp_sccp_nan_decode").unwrap(),
            func_ty,
        );
        let entry = func.get_entry_block(&ctx);
        let out_pnan_f32 = entry.deref(&ctx).get_argument(0);
        let out_nnan_f32 = entry.deref(&ctx).get_argument(1);
        let out_pnan_e4m3 = entry.deref(&ctx).get_argument(2);
        let out_nnan_e4m3 = entry.deref(&ctx).get_argument(3);

        let pnan_attr = FloatAttr::from_fp8_bits(&ctx, Fp8Format::E5M2, 0x7e).unwrap();
        let nnan_attr = FloatAttr::from_fp8_bits(&ctx, Fp8Format::E5M2, 0xfe).unwrap();
        let c_pnan = ConstantOp::new(&mut ctx, Box::new(pnan_attr));
        let c_nnan = ConstantOp::new(&mut ctx, Box::new(nnan_attr));
        let pnan_val = c_pnan.get_result(&ctx);
        let nnan_val = c_nnan.get_result(&ctx);

        let dec_p = FpCastOp::new(
            &mut ctx,
            f32_ty,
            pnan_val,
            FloatOverflowPolicy::DecodePreserve,
        );
        let dec_n = FpCastOp::new(
            &mut ctx,
            f32_ty,
            nnan_val,
            FloatOverflowPolicy::DecodePreserve,
        );
        let dec_p_val = dec_p.get_result(&ctx);
        let dec_n_val = dec_n.get_result(&ctx);
        let reenc_p = FpCastOp::new(
            &mut ctx,
            e4m3_ty,
            dec_p_val,
            FloatOverflowPolicy::SaturateFinite,
        );
        let reenc_n = FpCastOp::new(
            &mut ctx,
            e4m3_ty,
            dec_n_val,
            FloatOverflowPolicy::SaturateFinite,
        );
        let reenc_p_val = reenc_p.get_result(&ctx);
        let reenc_n_val = reenc_n.get_result(&ctx);

        let st1 = StoreOp::new(&mut ctx, out_pnan_f32, dec_p_val);
        let st2 = StoreOp::new(&mut ctx, out_nnan_f32, dec_n_val);
        let st3 = StoreOp::new(&mut ctx, out_pnan_e4m3, reenc_p_val);
        let st4 = StoreOp::new(&mut ctx, out_nnan_e4m3, reenc_n_val);
        let ret = ReturnOp::new(&mut ctx);
        for op in [
            c_pnan.get_operation(),
            c_nnan.get_operation(),
            dec_p.get_operation(),
            dec_n.get_operation(),
            reenc_p.get_operation(),
            reenc_n.get_operation(),
            st1.get_operation(),
            st2.get_operation(),
            st3.get_operation(),
            st4.get_operation(),
            ret.get_operation(),
        ] {
            op.insert_at_back(entry, &ctx);
        }

        let mut analyses = AnalysisManager::default();
        SCCPPass.run(func.get_operation(), &mut ctx, &mut analyses)?;

        // None of the NaN decodes or decode-encode chains may fold to an f32 NaN constant
        // (which C++ `format_const` would emit as sign-erasing `(0.0f/0.0f)`).
        let remaining_fp_casts = entry
            .deref(&ctx)
            .iter(&ctx)
            .filter(|op| op.is_op::<FpCastOp>(&ctx))
            .count();
        assert_eq!(remaining_fp_casts, 4);
        Ok(())
    }
}
