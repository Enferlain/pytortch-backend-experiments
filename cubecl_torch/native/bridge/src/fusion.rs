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
use cubecl_stage0::replay;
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
}

/// Launch argument for [`RecordedWriteDestination`].
#[derive(CubeType, CubeLaunch)]
pub struct RecordedWriteArg {
    pub buffers: Sequence<RecordedBuffer>,
    pub shape: Sequence<u32>,
    pub strides: Sequence<u32>,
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
    },
    Prepared {
        buffers: SequenceArg<RecordedBuffer>,
        shape: SequenceArg<u32>,
        strides: SequenceArg<u32>,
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
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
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
            } => {
                let Unbound {
                    spec,
                    vector_value_count: vector_size,
                    geometry,
                } = *unbound;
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
                let replay = Arc::new(ReplayWriteSpec {
                    ops_json,
                    input_id,
                    buffer_slots,
                    total_buffers,
                    mapping,
                    vector_size,
                    spec,
                    bool_output,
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
        let lane_coords =
            self.replay
                .mapping
                .decode_line_lanes(scope, index, self.replay.vector_size);
        for (lane, (linear, scalars)) in lane_coords.into_iter().enumerate() {
            let mut lane_val = if self.replay.vector_size == 1 {
                value
            } else {
                scope.register_with_result(&CompositeExtractOp::new(scope.ctx_mut(), value, lane))
            };
            if self.replay.bool_output {
                let zero = (0u32).into_expand(scope).read_value(scope);
                lane_val =
                    scope.register_with_result(&INotEqualOp::new(scope.ctx_mut(), lane_val, zero));
            }
            let mut values = HashMap::from([(self.replay.input_id.clone(), lane_val)]);
            replay::emit(
                scope,
                &self.ops,
                &self.arrays,
                linear,
                &scalars,
                &mut values,
            )
            .expect("recorded write ops replay");
        }
    }
}

impl<E: Numeric> WritesLines<E> for RecordedSinkBacking<E> {}
