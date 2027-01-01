//! Reusable `cubecl-tile` fusion adapters for replaying recorded descriptor bodies.
//!
//! This module is intentionally operation-family-agnostic: it exposes
//! [`RecordedReadOperand`] (`TileOperand` over `GlobalOperand::source`) and
//! [`RecordedWriteDestination`] (`Destination` / `DestinationLaunch` over
//! `GlobalOperand::sink`), plus multi-dtype [`RecordedBuffer`] launch arguments
//! and a general [`CoordMapping`] from a tile's 1D scalar offset to Inductor's
//! `(linear, scalars)` replay coordinates.
//!
//! Operation-specific code (such as `fused.rs` for reductions) supplies the
//! [`CoordMapping`] and split op lists without baking reduction assumptions into
//! the tile-operand / destination adapters.

use core::marker::PhantomData;
use cubecl::ir::{
    ElemType, ExpandValue, Scope, UIntKind, VectorSize,
    attributes::BufferIOAttr,
    dialect::{
        cmp::INotEqualOp,
        general::CastOp,
        math::{IAddOp, IMulOp, SDivOp, SRemOp, UDivOp, URemOp},
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    pliron::{r#type::Typed, value::Value as IrValue},
    types::{VectorType, scalar::BoolType},
};
use cubecl::prelude::*;
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, ReadsLines, WriteOnly,
    WritesLines,
};
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{Destination, DestinationLaunch, TileOperand, Unbound};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{Partitioning, Tile, TileSpec};
use cubecl::unexpanded;
use cubecl_torch_compiler::replay;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;

/// Compilation argument for [`RecordedBuffer`]: its storage element type and,
/// when aliased to an earlier kernel buffer binding (e.g. a buffer read in a
/// prologue and also referenced or written in an epilogue), that binding's
/// position.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecordedBufferCompArg {
    pub elem: ElemType,
    pub inplace: Option<usize>,
}

/// One recorded buffer as a kernel argument: a global buffer whose element type
/// is part of its compilation argument, so buffers of different dtypes sit in
/// one [`Sequence`].
pub struct RecordedBuffer;

#[derive(Clone)]
pub struct RecordedBufferExpand {
    pub value: IrValue,
}

impl CubeType for RecordedBuffer {
    type ExpandType = RecordedBufferExpand;
}

impl LaunchArg for RecordedBuffer {
    type RuntimeArg = (BufferArg, ElemType, bool);
    type CompilationArg = RecordedBufferCompArg;

    fn register(
        (arg, elem, writable): Self::RuntimeArg,
        launcher: &mut KernelLauncher,
    ) -> RecordedBufferCompArg {
        let inplace = match &arg {
            BufferArg::Handle { .. } => None,
            BufferArg::Alias { input_pos, .. } => Some(*input_pos),
        };
        let io = if writable {
            BufferIOAttr::ReadWrite
        } else {
            BufferIOAttr::ReadOnly
        };
        launcher.declaring_io(io, |launcher| {
            launcher.register_buffer(arg, elem.size(), 1);
        });
        RecordedBufferCompArg { elem, inplace }
    }

    fn expand(arg: &RecordedBufferCompArg, builder: &mut KernelBuilder) -> RecordedBufferExpand {
        let value = match arg.inplace {
            Some(pos) => builder.inplace(pos),
            None => {
                let ty = arg.elem.to_type(builder.scope.ctx());
                builder.buffer(ty)
            }
        };
        RecordedBufferExpand { value }
    }
}

impl IntoExpand for RecordedBufferExpand {
    type Expand = Self;
    fn into_expand(self, _: &Scope) -> Self {
        self
    }
}

impl ExpandTypeClone for RecordedBufferExpand {
    fn clone_unchecked(&self) -> Self {
        self.clone()
    }
}

impl PlaceExpand for RecordedBufferExpand {
    fn create_mut_place(self, _: &Scope) -> Self {
        self
    }

    fn read_place(self, _: &Scope) -> Self {
        self
    }
}

impl CubeDebug for RecordedBufferExpand {}

impl AsRefExpand for RecordedBufferExpand {
    fn __expand_ref_method(&self, _: &Scope) -> &Self {
        self
    }
}

impl AsMutExpand for RecordedBufferExpand {
    fn __expand_ref_mut_method(&mut self, _: &Scope) -> &mut Self {
        self
    }
}

/// Maps a 1D scalar offset under a non-overlapping `(shape, strides)` layout
/// into Inductor's `(linear, scalars)` replay coordinates.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CoordMapping {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    /// Axes folded row-major into Inductor's `linear` (`xindex`) coordinate.
    pub linear_axes: Vec<usize>,
    /// Axes forwarded as `scalars` slots to `replay::emit`; `None` emits `0i64`.
    pub scalar_axes: Vec<Option<usize>>,
}

impl CoordMapping {
    /// Total addressable scalar span (`1 + sum((dim - 1) * stride)`).
    pub fn span(&self) -> usize {
        1 + self
            .shape
            .iter()
            .zip(&self.strides)
            .map(|(d, s)| d.saturating_sub(1) * s)
            .sum::<usize>()
    }

    /// Decodes a 1D `int64` scalar `offset` into `(linear, scalars)` IR values.
    fn decode_to_replay(&self, scope: &Scope, offset: IrValue) -> (IrValue, Vec<IrValue>) {
        let coords = decode_coords(scope, offset, &self.shape, &self.strides, false);
        let linear = fold_linear(scope, &coords, &self.linear_axes, &self.shape);
        let scalars = self.coords_to_scalars(scope, &coords);
        (linear, scalars)
    }

    fn coords_to_scalars(&self, scope: &Scope, coords: &[IrValue]) -> Vec<IrValue> {
        self.scalar_axes
            .iter()
            .map(|axis| match axis {
                Some(a) => coords[*a],
                None => int64(scope, 0),
            })
            .collect()
    }

    /// Innermost stride-1 axis when every vector line stays inside a single row
    /// along that axis (`shape[a] % vector_size == 0` and every other non-unit
    /// axis stride is a multiple of `vector_size`).
    fn aligned_inner_axis(&self, vector_size: usize) -> Option<usize> {
        if vector_size <= 1 {
            return None;
        }
        let inner = (0..self.shape.len()).find(|&a| self.shape[a] > 1 && self.strides[a] == 1)?;
        if !self.shape[inner].is_multiple_of(vector_size) {
            return None;
        }
        let all_aligned = (0..self.shape.len())
            .filter(|&a| a != inner && self.shape[a] > 1)
            .all(|a| self.strides[a].is_multiple_of(vector_size));
        all_aligned.then_some(inner)
    }

    /// Decodes all `vector_size` lanes of line `index` into `(linear, scalars)`
    /// pairs, hoisting outer-axis coordinate decoding when the line stays inside
    /// a single stride-1 axis and using unsigned 32-bit div/rem whenever the
    /// layout span fits in `u32`.
    pub(crate) fn decode_line_lanes(
        &self,
        scope: &Scope,
        index: NativeExpand<usize>,
        vector_size: usize,
    ) -> Vec<(IrValue, Vec<IrValue>)> {
        let use_u32 = self.span() <= u32::MAX as usize;
        if let Some(inner) = self.aligned_inner_axis(vector_size) {
            let base = line_base_offset(scope, index, vector_size, use_u32);
            let base_coords = decode_coords(scope, base, &self.shape, &self.strides, use_u32);
            let inner_in_linear = self.linear_axes.contains(&inner);
            let inner_is_last_linear = self.linear_axes.last() == Some(&inner);
            let linear_base = (!inner_in_linear || inner_is_last_linear)
                .then(|| fold_linear(scope, &base_coords, &self.linear_axes, &self.shape));
            let base_scalars = self.coords_to_scalars(scope, &base_coords);
            let inner_in_scalars = self.scalar_axes.contains(&Some(inner));
            (0..vector_size)
                .map(|lane| {
                    if lane == 0 {
                        let linear = linear_base.unwrap_or_else(|| {
                            fold_linear(scope, &base_coords, &self.linear_axes, &self.shape)
                        });
                        return (linear, base_scalars.clone());
                    }
                    let inner_lane = lane_offset(scope, base_coords[inner], lane);
                    let linear = if let Some(lb) = linear_base {
                        if inner_in_linear {
                            lane_offset(scope, lb, lane)
                        } else {
                            lb
                        }
                    } else {
                        let mut coords = base_coords.clone();
                        coords[inner] = inner_lane;
                        fold_linear(scope, &coords, &self.linear_axes, &self.shape)
                    };
                    let scalars = if inner_in_scalars {
                        self.scalar_axes
                            .iter()
                            .enumerate()
                            .map(|(i, axis)| match axis {
                                Some(a) if *a == inner => inner_lane,
                                _ => base_scalars[i],
                            })
                            .collect()
                    } else {
                        base_scalars.clone()
                    };
                    (linear, scalars)
                })
                .collect()
        } else {
            let base = line_base_offset(scope, index, vector_size, use_u32);
            (0..vector_size)
                .map(|lane| {
                    let offset = if use_u32 {
                        lane_offset_u32(scope, base, lane)
                    } else {
                        lane_offset(scope, base, lane)
                    };
                    if use_u32 {
                        let coords = decode_coords(scope, offset, &self.shape, &self.strides, true);
                        let linear = fold_linear(scope, &coords, &self.linear_axes, &self.shape);
                        let scalars = self.coords_to_scalars(scope, &coords);
                        (linear, scalars)
                    } else {
                        self.decode_to_replay(scope, offset)
                    }
                })
                .collect()
        }
    }
}

pub(crate) fn int64(s: &Scope, v: usize) -> IrValue {
    replay::constant(s, v as i64, "int64").expect("an int64 constant")
}

fn uint32(s: &Scope, v: usize) -> IrValue {
    (v as u32).into_expand(s).read_value(s)
}

pub(crate) fn to_int64(s: &Scope, v: IrValue) -> IrValue {
    let ty = replay::elem("int64").expect("int64").to_type(s.ctx());
    s.register_with_result(&CastOp::new(s.ctx_mut(), ty, v))
}

fn to_uint32(s: &Scope, v: IrValue) -> IrValue {
    let ty = ElemType::UInt(UIntKind::U32).to_type(s.ctx());
    s.register_with_result(&CastOp::new(s.ctx_mut(), ty, v))
}

/// Coordinates of scalar `offset` (`uint32` when `use_u32`, else `int64`) in a
/// non-overlapping layout, outermost stride first, returned as `int64` IR values.
fn decode_coords(
    s: &Scope,
    offset: IrValue,
    shape: &[usize],
    strides: &[usize],
    use_u32: bool,
) -> Vec<IrValue> {
    let mut order: Vec<usize> = (0..shape.len()).filter(|&a| shape[a] > 1).collect();
    order.sort_by_key(|&a| std::cmp::Reverse(strides[a]));
    let mut coords = vec![int64(s, 0); shape.len()];
    let mut rest = offset;
    for (idx, a) in order.iter().copied().enumerate() {
        let is_last = idx + 1 == order.len();
        if strides[a] == 1 && is_last {
            coords[a] = if use_u32 { to_int64(s, rest) } else { rest };
            break;
        }
        if use_u32 {
            let stride = uint32(s, strides[a]);
            let q = s.register_with_result(&UDivOp::new(s.ctx_mut(), rest, stride));
            coords[a] = to_int64(s, q);
            if !is_last {
                rest = s.register_with_result(&URemOp::new(s.ctx_mut(), rest, stride));
            }
        } else {
            let stride = int64(s, strides[a]);
            coords[a] = s.register_with_result(&SDivOp::new(s.ctx_mut(), rest, stride));
            if !is_last {
                rest = s.register_with_result(&SRemOp::new(s.ctx_mut(), rest, stride));
            }
        }
    }
    coords
}

/// Row-major linear index over `linear_axes` of `coords`.
fn fold_linear(s: &Scope, coords: &[IrValue], linear_axes: &[usize], shape: &[usize]) -> IrValue {
    let mut index: Option<IrValue> = None;
    for &a in linear_axes {
        index = Some(match index {
            None => coords[a],
            Some(prev) => {
                let scaled =
                    s.register_with_result(&IMulOp::new(s.ctx_mut(), prev, int64(s, shape[a])));
                s.register_with_result(&IAddOp::new(s.ctx_mut(), scaled, coords[a]))
            }
        });
    }
    index.unwrap_or_else(|| int64(s, 0))
}

pub(crate) fn build_array_table(
    buffers: &SequenceExpand<RecordedBuffer>,
    buffer_slots: &[usize],
    total_buffers: usize,
) -> Vec<IrValue> {
    let local: Vec<IrValue> = buffers.iter_cloned().map(|b| b.value).collect();
    if local.is_empty() {
        return Vec::new();
    }
    let mut arrays = vec![local[0]; total_buffers];
    for (local_i, &desc_idx) in buffer_slots.iter().enumerate() {
        arrays[desc_idx] = local[local_i];
    }
    arrays
}

pub(crate) fn gather_lanes(
    s: &Scope,
    lanes: usize,
    elem: ElemType,
    lane: impl Fn(usize) -> IrValue,
) -> IrValue {
    let values: Vec<IrValue> = (0..lanes).map(lane).collect();
    if lanes == 1 {
        return values[0];
    }
    let ty = VectorType::get(s.ctx(), elem.to_type(s.ctx()), lanes).to_handle();
    s.register_with_result(&CompositeConstructOp::new(s.ctx_mut(), ty, values))
}

fn line_base_offset(
    scope: &Scope,
    index: NativeExpand<usize>,
    vector_size: usize,
    use_u32: bool,
) -> IrValue {
    let raw = index.read_value(scope);
    if use_u32 {
        let idx = to_uint32(scope, raw);
        if vector_size == 1 {
            idx
        } else {
            scope.register_with_result(&IMulOp::new(
                scope.ctx_mut(),
                idx,
                uint32(scope, vector_size),
            ))
        }
    } else {
        let idx = to_int64(scope, raw);
        if vector_size == 1 {
            idx
        } else {
            scope.register_with_result(&IMulOp::new(
                scope.ctx_mut(),
                idx,
                int64(scope, vector_size),
            ))
        }
    }
}

pub(crate) fn lane_offset(scope: &Scope, base: IrValue, lane: usize) -> IrValue {
    if lane == 0 {
        base
    } else {
        scope.register_with_result(&IAddOp::new(scope.ctx_mut(), base, int64(scope, lane)))
    }
}

fn lane_offset_u32(scope: &Scope, base: IrValue, lane: usize) -> IrValue {
    if lane == 0 {
        base
    } else {
        scope.register_with_result(&IAddOp::new(scope.ctx_mut(), base, uint32(scope, lane)))
    }
}

// ===========================================================================
// RecordedReadOperand (TileOperand over GlobalOperand::source)
// ===========================================================================

/// Comptime specification for replaying a recorded read body inside a tile.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReplayReadSpec {
    pub ops_json: String,
    pub result_id: String,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub mapping: CoordMapping,
    pub vector_size: usize,
    pub spec: TileSpec,
}

/// Launch argument for [`RecordedReadOperand`].
#[derive(CubeType, CubeLaunch)]
pub struct RecordedReadArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub shape: Sequence<u32>,
    pub strides: Sequence<u32>,
    #[cube(comptime)]
    pub rank: usize,
    #[cube(comptime)]
    pub replay: Arc<ReplayReadSpec>,
}

/// A reusable [`TileOperand`] whose tile loads replay a recorded descriptor
/// prologue via [`GlobalOperand::source`].
pub struct RecordedReadOperand;

impl RecordedReadOperand {
    /// Builds the runtime launch argument from an [`Unbound`] tile spec derived
    /// by a `cubecl-tile` launcher.
    pub fn arg(
        buffers: SequenceArg<RecordedBuffer>,
        unbound: Unbound,
        ops_json: String,
        result_id: String,
        buffer_slots: Vec<usize>,
        total_buffers: usize,
        mapping: CoordMapping,
    ) -> RecordedReadArgLaunch {
        let Unbound {
            spec,
            vector_value_count: vector_size,
            geometry,
        } = unbound;
        let shape: SequenceArg<u32> = geometry
            .shape()
            .iter()
            .map(|&e| u32::try_from(e).expect("geometry extent fits u32"))
            .collect();
        let strides: SequenceArg<u32> = geometry
            .strides()
            .iter()
            .map(|&s| u32::try_from(s).expect("geometry stride fits u32"))
            .collect();
        let rank = geometry.rank();
        let replay = Arc::new(ReplayReadSpec {
            ops_json,
            result_id,
            buffer_slots,
            total_buffers,
            mapping,
            vector_size,
            spec,
        });
        RecordedReadArgLaunch::new(buffers, shape, strides, rank, replay)
    }

    /// Builds a warm prepared launch argument reusing a frozen `Arc<ReplayReadSpec>`.
    pub fn arg_prepared(
        buffers: SequenceArg<RecordedBuffer>,
        shape: &[u32],
        strides: &[u32],
        replay: Arc<ReplayReadSpec>,
    ) -> RecordedReadArgLaunch {
        let shape_seq: SequenceArg<u32> = shape.iter().copied().collect();
        let strides_seq: SequenceArg<u32> = strides.iter().copied().collect();
        RecordedReadArgLaunch::new(buffers, shape_seq, strides_seq, shape.len(), replay)
    }
}

#[cube]
impl TileOperand for RecordedReadOperand {
    type Arg = RecordedReadArg;

    fn tile<E: Numeric>(arg: &Self::Arg, partitioning: &Partitioning) -> Tile {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
        }
        let source = recorded_source::<E>(&arg.buffers, comptime!(Arc::clone(&arg.replay)));
        GlobalOperand::source::<E>(
            source,
            geometry,
            comptime!(arg.replay.vector_size),
            comptime!(partitioning.space().clone()),
            comptime!(arg.replay.spec.clone()),
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()))
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn recorded_source<E: Numeric>(
    _buffers: &Sequence<RecordedBuffer>,
    _replay: Arc<ReplayReadSpec>,
) -> ErasedTensor<E, ReadOnly> {
    unexpanded!()
}

mod recorded_source {
    use super::*;

    pub fn expand<E: Numeric>(
        _scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        replay: Arc<ReplayReadSpec>,
    ) -> ErasedTensorExpand<E, ReadOnly> {
        let ops: Vec<Value> =
            serde_json::from_str(&replay.ops_json).expect("valid recorded read ops JSON");
        let arrays = build_array_table(buffers, &replay.buffer_slots, replay.total_buffers);
        ErasedTensorExpand::new(RecordedSourceBacking::<E> {
            ops,
            arrays,
            replay,
            _e: PhantomData,
        })
    }
}

struct RecordedSourceBacking<E: Numeric> {
    ops: Vec<Value>,
    arrays: Vec<IrValue>,
    replay: Arc<ReplayReadSpec>,
    _e: PhantomData<E>,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for RecordedSourceBacking<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.replay.vector_size
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.replay
            .mapping
            .span()
            .div_ceil(self.replay.vector_size)
            .into_expand(scope)
    }

    fn __expand_read_line_method(&self, scope: &Scope, index: NativeExpand<usize>) -> ExpandValue {
        let elem = E::elem_type(scope);
        let lane_coords =
            self.replay
                .mapping
                .decode_line_lanes(scope, index, self.replay.vector_size);
        let gathered = gather_lanes(scope, self.replay.vector_size, elem, |lane| {
            let (linear, ref scalars) = lane_coords[lane];
            let mut values = HashMap::new();
            replay::emit(scope, &self.ops, &self.arrays, linear, scalars, &mut values)
                .expect("recorded read ops replay");
            let mut v = values[&self.replay.result_id];
            if v.get_type(scope.ctx()) == BoolType::get(scope.ctx()).to_handle()
                && elem != ElemType::Bool
            {
                let ty = elem.to_type(scope.ctx());
                v = scope.register_with_result(&CastOp::new(scope.ctx_mut(), ty, v));
            }
            v
        });
        ExpandValue::from(gathered)
    }
}

impl<E: Numeric> ReadsLines<E> for RecordedSourceBacking<E> {}

// ===========================================================================
// RecordedWriteDestination (Destination + DestinationLaunch over GlobalOperand::sink)
// ===========================================================================

/// Comptime specification for replaying a recorded write epilogue through a
/// [`Destination`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReplayWriteSpec {
    pub ops_json: String,
    pub input_id: String,
    pub buffer_slots: Vec<usize>,
    pub total_buffers: usize,
    pub mapping: CoordMapping,
    pub vector_size: usize,
    pub spec: TileSpec,
    pub bool_output: bool,
    /// Per-descriptor-buffer alignment guarantee in bytes (clamped to powers of
    /// two in `1..=16`, indexed by descriptor buffer slot). Empty means scalar
    /// alignment (`1`) for every buffer.
    pub buffer_aligns: Vec<usize>,
}

/// Launch argument for [`RecordedWriteDestination`].
#[derive(CubeType, CubeLaunch)]
pub struct RecordedWriteArg {
    pub buffers: Sequence<RecordedBuffer>,
    #[cube(comptime)]
    pub shape: Vec<u32>,
    #[cube(comptime)]
    pub strides: Vec<u32>,
    #[cube(comptime)]
    pub rank: usize,
    #[cube(comptime)]
    pub replay: Arc<ReplayWriteSpec>,
}

/// Host operand passed to [`DestinationLaunch::arg`] for
/// [`RecordedWriteDestination`].
pub enum RecordedWriteOperand {
    Unbound {
        buffers: SequenceArg<RecordedBuffer>,
        unbound: Box<Unbound>,
        ops_json: String,
        input_id: String,
        buffer_slots: Vec<usize>,
        total_buffers: usize,
        mapping: CoordMapping,
        bool_output: bool,
        buffer_aligns: Vec<usize>,
    },
    Prepared {
        buffers: SequenceArg<RecordedBuffer>,
        shape: Vec<u32>,
        strides: Vec<u32>,
        rank: usize,
        replay: Arc<ReplayWriteSpec>,
    },
}

/// A reusable [`Destination`] / [`DestinationLaunch`] whose stores replay a
/// recorded descriptor epilogue via [`GlobalOperand::sink`].
pub struct RecordedWriteDestination;

#[cube]
impl Destination for RecordedWriteDestination {
    type Arg<E: Numeric> = RecordedWriteArg;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(
                u32::new(comptime!(arg.shape[dimension] as i64)),
                u32::new(comptime!(arg.strides[dimension] as i64)),
            );
        }
        let sink = recorded_sink::<E>(&arg.buffers, comptime!(Arc::clone(&arg.replay)));
        GlobalOperand::sink::<E>(
            sink,
            geometry,
            comptime!(arg.replay.vector_size),
            comptime!(partitioning.space().clone()),
            comptime!(arg.replay.spec.clone()),
            comptime!(Write::Replace),
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()))
    }
}

impl DestinationLaunch for RecordedWriteDestination {
    type Operand = RecordedWriteOperand;

    fn arg<E: Numeric>(operand: RecordedWriteOperand) -> RecordedWriteArgLaunch {
        match operand {
            RecordedWriteOperand::Unbound {
                buffers,
                unbound,
                ops_json,
                input_id,
                buffer_slots,
                total_buffers,
                mapping,
                bool_output,
                buffer_aligns,
            } => {
                let Unbound {
                    spec,
                    vector_value_count: vector_size,
                    geometry,
                } = *unbound;
                let shape: Vec<u32> = geometry
                    .shape()
                    .iter()
                    .map(|&e| u32::try_from(e).expect("geometry extent fits u32"))
                    .collect();
                let strides: Vec<u32> = geometry
                    .strides()
                    .iter()
                    .map(|&s| u32::try_from(s).expect("geometry stride fits u32"))
                    .collect();
                let rank = geometry.rank();
                let replay = Arc::new(ReplayWriteSpec {
                    ops_json,
                    input_id,
                    buffer_slots,
                    total_buffers,
                    mapping,
                    vector_size,
                    spec,
                    bool_output,
                    buffer_aligns,
                });
                RecordedWriteArgLaunch::new(buffers, shape, strides, rank, replay)
            }
            RecordedWriteOperand::Prepared {
                buffers,
                shape,
                strides,
                rank,
                replay,
            } => RecordedWriteArgLaunch::new(buffers, shape, strides, rank, replay),
        }
    }
}

#[allow(clippy::extra_unused_type_parameters)]
fn recorded_sink<E: Numeric>(
    _buffers: &Sequence<RecordedBuffer>,
    _replay: Arc<ReplayWriteSpec>,
) -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod recorded_sink {
    use super::*;

    pub fn expand<E: Numeric>(
        _scope: &Scope,
        buffers: &SequenceExpand<RecordedBuffer>,
        replay: Arc<ReplayWriteSpec>,
    ) -> ErasedTensorExpand<E, WriteOnly> {
        let ops: Vec<Value> =
            serde_json::from_str(&replay.ops_json).expect("valid recorded write ops JSON");
        let arrays = build_array_table(buffers, &replay.buffer_slots, replay.total_buffers);
        ErasedTensorExpand::new(RecordedSinkBacking::<E> {
            ops,
            arrays,
            replay,
            _e: PhantomData,
        })
    }
}

struct RecordedSinkBacking<E: Numeric> {
    ops: Vec<Value>,
    arrays: Vec<IrValue>,
    replay: Arc<ReplayWriteSpec>,
    _e: PhantomData<E>,
}

impl<E: Numeric> ErasedTensorOperationsExpand<E> for RecordedSinkBacking<E> {
    fn __expand_vector_size_method(&self, _scope: &Scope) -> VectorSize {
        self.replay.vector_size
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        self.replay
            .mapping
            .span()
            .div_ceil(self.replay.vector_size)
            .into_expand(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        scope: &Scope,
        index: NativeExpand<usize>,
        value: ExpandValue,
    ) {
        let value = value.read_value(scope);
        let vector_size = self.replay.vector_size;
        let lane_coords = self
            .replay
            .mapping
            .decode_line_lanes(scope, index, vector_size);
        let per_lane_seeds: Vec<HashMap<String, IrValue>> = (0..vector_size)
            .map(|lane| {
                let mut lane_val = if vector_size == 1 {
                    value
                } else {
                    scope.register_with_result(&CompositeExtractOp::new(
                        scope.ctx_mut(),
                        value,
                        lane,
                    ))
                };
                if self.replay.bool_output {
                    let zero = (0u32).into_expand(scope).read_value(scope);
                    lane_val = scope.register_with_result(&INotEqualOp::new(
                        scope.ctx_mut(),
                        lane_val,
                        zero,
                    ));
                }
                HashMap::from([(self.replay.input_id.clone(), lane_val)])
            })
            .collect();
        let plans = plan_write_epilogue_ops(
            &self.ops,
            &self.replay.mapping,
            vector_size,
            &self.replay.buffer_aligns,
        );
        replay::emit_vector_linear_line(
            scope,
            &self.ops,
            &self.arrays,
            &lane_coords,
            &plans,
            &per_lane_seeds,
        )
        .expect("recorded write ops replay");
    }
}

impl<E: Numeric> WritesLines<E> for RecordedSinkBacking<E> {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinearLaneBehavior {
    /// Identical index across all `vector_size` lanes; `aligned` is true when the
    /// value is statically a multiple of `vector_size`.
    Invariant { aligned: bool },
    /// Advances by `+1` per lane with lane-0 index statically divisible by `vector_size`.
    UnitStrideAligned,
    /// General / strided / dynamic access; must stay scalar.
    General,
}

fn analyze_linear_index(idx: &Value, inner_dim: usize, vector_size: usize) -> LinearLaneBehavior {
    let vs = vector_size as i64;
    let idim = inner_dim as i64;
    match idx["op"].as_str().unwrap_or("") {
        "linear" => LinearLaneBehavior::UnitStrideAligned,
        "constant" => {
            let v = idx["value"].as_i64().unwrap_or(1);
            LinearLaneBehavior::Invariant {
                aligned: v.rem_euclid(vs) == 0,
            }
        }
        "scalar" => LinearLaneBehavior::Invariant { aligned: false },
        "mod" => {
            let Some(args) = idx["args"].as_array() else {
                return LinearLaneBehavior::General;
            };
            if args.len() != 2 {
                return LinearLaneBehavior::General;
            }
            if args[0]["op"].as_str() == Some("linear")
                && args[1]["op"].as_str() == Some("constant")
                && let Some(c) = args[1]["value"].as_i64()
                && c > 0
                && idim % c == 0
                && c % vs == 0
            {
                LinearLaneBehavior::UnitStrideAligned
            } else {
                LinearLaneBehavior::General
            }
        }
        "floor_div" => {
            let Some(args) = idx["args"].as_array() else {
                return LinearLaneBehavior::General;
            };
            if args.len() != 2 {
                return LinearLaneBehavior::General;
            }
            if args[0]["op"].as_str() == Some("linear")
                && args[1]["op"].as_str() == Some("constant")
                && let Some(c) = args[1]["value"].as_i64()
                && c > 0
                && (c % idim == 0 || (idim % c == 0 && c % vs == 0))
            {
                LinearLaneBehavior::Invariant { aligned: false }
            } else {
                LinearLaneBehavior::General
            }
        }
        "mul" => {
            let Some(args) = idx["args"].as_array() else {
                return LinearLaneBehavior::General;
            };
            if args.len() != 2 {
                return LinearLaneBehavior::General;
            }
            let a = analyze_linear_index(&args[0], inner_dim, vector_size);
            let b = analyze_linear_index(&args[1], inner_dim, vector_size);
            match (a, b) {
                (
                    LinearLaneBehavior::Invariant { aligned: a_al },
                    LinearLaneBehavior::Invariant { aligned: b_al },
                ) => LinearLaneBehavior::Invariant {
                    aligned: a_al || b_al,
                },
                _ => LinearLaneBehavior::General,
            }
        }
        "add" => {
            let Some(args) = idx["args"].as_array() else {
                return LinearLaneBehavior::General;
            };
            if args.len() != 2 {
                return LinearLaneBehavior::General;
            }
            let a = analyze_linear_index(&args[0], inner_dim, vector_size);
            let b = analyze_linear_index(&args[1], inner_dim, vector_size);
            match (a, b) {
                (
                    LinearLaneBehavior::Invariant { aligned: a_al },
                    LinearLaneBehavior::Invariant { aligned: b_al },
                ) => LinearLaneBehavior::Invariant {
                    aligned: a_al && b_al,
                },
                (
                    LinearLaneBehavior::Invariant { aligned: true },
                    LinearLaneBehavior::UnitStrideAligned,
                )
                | (
                    LinearLaneBehavior::UnitStrideAligned,
                    LinearLaneBehavior::Invariant { aligned: true },
                ) => LinearLaneBehavior::UnitStrideAligned,
                _ => LinearLaneBehavior::General,
            }
        }
        _ => LinearLaneBehavior::General,
    }
}

fn max_pow2_divisor(n: usize) -> usize {
    if n == 0 {
        1
    } else {
        1usize << n.trailing_zeros()
    }
}

fn plan_write_epilogue_ops(
    ops: &[Value],
    mapping: &CoordMapping,
    vector_size: usize,
    buffer_aligns: &[usize],
) -> Vec<replay::OpVecPlan> {
    if vector_size <= 1 || !vector_size.is_power_of_two() {
        return vec![replay::OpVecPlan::Scalar; ops.len()];
    }
    let Some(inner) = mapping.aligned_inner_axis(vector_size) else {
        return vec![replay::OpVecPlan::Scalar; ops.len()];
    };
    if mapping.linear_axes.last() != Some(&inner) || mapping.scalar_axes.contains(&Some(inner)) {
        return vec![replay::OpVecPlan::Scalar; ops.len()];
    }
    let inner_dim = mapping.shape[inner];
    ops.iter()
        .map(|op| {
            let kind = op["op"].as_str().unwrap_or("");
            if (kind != "load" && kind != "store") || op["validate"] == true {
                return replay::OpVecPlan::Scalar;
            }
            let Some(buf) = op["buffer"].as_u64().map(|v| v as usize) else {
                return replay::OpVecPlan::Scalar;
            };
            let Some(dtype) = op["dtype"].as_str() else {
                return replay::OpVecPlan::Scalar;
            };
            let Ok(elem_size) = replay::elem_bytes(dtype) else {
                return replay::OpVecPlan::Scalar;
            };
            let behavior = analyze_linear_index(&op["index"], inner_dim, vector_size);
            match behavior {
                LinearLaneBehavior::Invariant { .. } if kind == "load" => {
                    replay::OpVecPlan::Hoisted
                }
                LinearLaneBehavior::UnitStrideAligned => {
                    let buf_align = buffer_aligns.get(buf).copied().unwrap_or(1);
                    let max_bytes = buf_align.min(16);
                    if max_bytes < elem_size * 2 {
                        return replay::OpVecPlan::Scalar;
                    }
                    let max_elems = (max_bytes / elem_size).min(vector_size);
                    // Largest power of 2 <= max_elems dividing vector_size.
                    let mut width = 1usize;
                    while width * 2 <= max_elems && vector_size.is_multiple_of(width * 2) {
                        width *= 2;
                    }
                    let width = width.min(max_pow2_divisor(vector_size));
                    if width > 1 {
                        replay::OpVecPlan::AffineVector { width }
                    } else {
                        replay::OpVecPlan::Scalar
                    }
                }
                _ => replay::OpVecPlan::Scalar,
            }
        })
        .collect()
}

#[cfg(test)]
mod epilogue_vec_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plans_vector_loads_stores_and_hoisted_row_broadcasts() {
        let mapping = CoordMapping {
            shape: vec![128, 640],
            strides: vec![640, 1],
            linear_axes: vec![0, 1],
            scalar_axes: vec![],
        };
        let ops = vec![
            // Contiguous per-column bias[linear % 640] (BF16, 16-byte aligned) -> vec 8
            json!({"id": "b", "op": "load", "buffer": 0, "dtype": "bfloat16", "index": {"op": "mod", "args": [{"op": "linear"}, {"op": "constant", "value": 640}]}}),
            // Contiguous FP32 residual[linear] (16-byte aligned) -> vec 4
            json!({"id": "r", "op": "load", "buffer": 1, "dtype": "float32", "index": {"op": "linear"}}),
            // Row-broadcast scale[linear // 640] -> hoisted once per line
            json!({"id": "s", "op": "load", "buffer": 2, "dtype": "float32", "index": {"op": "floor_div", "args": [{"op": "linear"}, {"op": "constant", "value": 640}]}}),
            // Misaligned buffer -> scalar fallback
            json!({"id": "u", "op": "load", "buffer": 3, "dtype": "bfloat16", "index": {"op": "linear"}}),
            // Contiguous BF16 output store -> vec 8
            json!({"op": "store", "buffer": 4, "dtype": "bfloat16", "index": {"op": "linear"}, "args": ["out"]}),
        ];
        let plans = plan_write_epilogue_ops(&ops, &mapping, 8, &[16, 16, 16, 2, 16]);
        assert_eq!(
            plans,
            vec![
                replay::OpVecPlan::AffineVector { width: 8 },
                replay::OpVecPlan::AffineVector { width: 4 },
                replay::OpVecPlan::Hoisted,
                replay::OpVecPlan::Scalar,
                replay::OpVecPlan::AffineVector { width: 8 },
            ]
        );
    }
}
