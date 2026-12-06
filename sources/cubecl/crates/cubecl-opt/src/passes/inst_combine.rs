use cubecl_ir::{
    ContextExt as _, NamedRewrite,
    dialect::math::{FAddOp, FMulOp, FNegOp, FSubOp, FmaOp},
    interfaces::TypedExt as _,
    prelude::{Inserter as _, Rewriter as _, *},
    rewrite::MatchRewritePass,
    settings::FloatContraction,
    types::scalar::{Complex32Type, Complex64Type},
};

/// Combine a product and the add or subtract that consumes it into a single FMA operation,
/// unless the kernel turned [float contraction](FloatContraction) off.
///
/// Single-use products are preferred over same-block multi-use products; an add takes its left
/// operand's product when both qualify equally, else its right one, and self-subtraction `p - p`
/// is left uncontracted so exact zero is preserved.
pub type InstCombinePass = MatchRewritePass<InstCombine>;

#[derive(Default, Clone, Copy, NamedRewrite)]
pub struct InstCombine;

/// Which operand a subtraction leaves needing its sign flipped.
#[derive(Clone, Copy)]
enum Negate {
    /// `a * b + c`.
    Nothing,
    /// `a * b - c`.
    Addend,
    /// `c - a * b`, where flipping one factor flips the product.
    Factor,
}

/// The product `value` defines, if this is its only use.
fn lone_product(ctx: &Context, value: Value) -> Option<FMulOp> {
    let mul = value.defining_op()?.as_op::<FMulOp>(ctx)?;
    (mul.get_result(ctx).num_uses(ctx) == 1).then_some(mul)
}

/// A multi-use product `value` defined in the same basic block as its consumer.
///
/// Replacing `fadd`/`fsub` with `fma` keeps the same instruction count on GPU
/// targets (one `fma` instead of one `fadd`/`fsub`) without extending live
/// ranges across control-flow boundaries, matching LLVM's multi-use FMA
/// contraction for shared products (e.g. `dyw = dy * w` feeding both
/// `sum(dyw)` and `sum(dyw * xhat)`).
fn same_block_product(ctx: &Context, value: Value, user_op: Ptr<Operation>) -> Option<FMulOp> {
    let user_block = user_op.deref(ctx).get_parent_block()?;
    let mul = value.defining_op()?.as_op::<FMulOp>(ctx)?;
    (mul.get_operation().deref(ctx).get_parent_block() == Some(user_block)).then_some(mul)
}

/// The product, what is added to it, and what needs negating, for an `op` of the form
/// `a * b + c`, `a * b - c` or `c - a * b`, in either operand order.
///
/// Single-use products are preferred over same-block multi-use products so dead
/// multiplies are eliminated whenever possible. Self-operations (`p + p`, `p - p`)
/// never contract multi-use products so exact cancellation (`p - p == 0`) is preserved.
fn as_fma(ctx: &Context, op: Ptr<Operation>) -> Option<(FMulOp, Value, Negate)> {
    let candidate = if let Some(add) = op.as_op::<FAddOp>(ctx) {
        let (lhs, rhs) = (add.lhs(ctx), add.rhs(ctx));
        lone_product(ctx, lhs)
            .map(|mul| (mul, rhs, Negate::Nothing))
            .or_else(|| lone_product(ctx, rhs).map(|mul| (mul, lhs, Negate::Nothing)))
            .or_else(|| {
                (lhs != rhs).then(|| {
                    same_block_product(ctx, lhs, op)
                        .map(|mul| (mul, rhs, Negate::Nothing))
                        .or_else(|| {
                            same_block_product(ctx, rhs, op).map(|mul| (mul, lhs, Negate::Nothing))
                        })
                })?
            })
    } else {
        let sub = op.as_op::<FSubOp>(ctx)?;
        let (lhs, rhs) = (sub.lhs(ctx), sub.rhs(ctx));
        lone_product(ctx, lhs)
            .map(|mul| (mul, rhs, Negate::Addend))
            .or_else(|| lone_product(ctx, rhs).map(|mul| (mul, lhs, Negate::Factor)))
            .or_else(|| {
                (lhs != rhs).then(|| {
                    same_block_product(ctx, lhs, op)
                        .map(|mul| (mul, rhs, Negate::Addend))
                        .or_else(|| {
                            same_block_product(ctx, rhs, op).map(|mul| (mul, lhs, Negate::Factor))
                        })
                })?
            })
    }?;

    // `fma` exists for real scalars and real vectors: the backends emit the
    // target's native call (or a vectorized one), and there is no complex
    // overload — a complex FMA does not compile. Test the *scalar* type, since a
    // complex vector's own type is a vector, not a complex scalar.
    let scalar = candidate.0.lhs(ctx).scalar_ty(ctx);
    let scalar = scalar.deref(ctx);
    (!scalar.is::<Complex32Type>() && !scalar.is::<Complex64Type>()).then_some(candidate)
}

impl MatchRewrite for InstCombine {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        ctx.float_contraction() == FloatContraction::Allowed && as_fma(ctx, op).is_some()
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        let Some((mul, addend, negate)) = as_fma(ctx, op) else {
            return Ok(());
        };
        let (mut a, b, mut c) = (mul.lhs(ctx), mul.rhs(ctx), addend);

        let flip = match negate {
            Negate::Nothing => None,
            Negate::Addend => Some(c),
            Negate::Factor => Some(a),
        };
        if let Some(value) = flip {
            let neg = FNegOp::new(ctx, value);
            rewriter.insert_op(ctx, &neg);
            match negate {
                Negate::Addend => c = neg.get_result(ctx),
                _ => a = neg.get_result(ctx),
            }
        }

        let fma = FmaOp::new(ctx, a, b, c);
        rewriter.insert_op(ctx, &fma);
        rewriter.replace_operation(ctx, op, fma.get_operation());
        if mul.get_result(ctx).num_uses(ctx) == 0 {
            rewriter.erase_operation(ctx, mul.get_operation());
        }
        Ok(())
    }
}
