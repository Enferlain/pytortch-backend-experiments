//! Fused reduction over `cubek-reduce`'s `TileOperand` + `DestinationLaunch` seam.
//!
//! Splits a schema-3 reduction descriptor at its single `sum` reduction into a
//! prologue (read body) and epilogue (write body), builds the reduction
//! [`CoordMapping`]s and buffer-aliasing tables, and launches any non-atomic
//! [`ReduceCandidate`] via [`ReduceCandidate::launch_unbound_to`] using the
//! reusable adapters in [`crate::fusion`].

use crate::fusion::{
    CoordMapping, RecordedBuffer, RecordedReadOperand, RecordedWriteDestination,
    RecordedWriteOperand, ReplayReadSpec, ReplayWriteSpec,
};
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::*;
use cubecl::tile::Geometry;
use cubecl_torch_compiler::replay;
use cubek_reduce::ReduceOperation;
use cubek_reduce::kernels::{
    PreparedReduceUnboundLaunch, ReduceCandidate, ReduceElements, ReduceTensors, ReduceWorkspace,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type Error = Box<dyn std::error::Error>;

/// A reduction descriptor split into prologue and epilogue bodies plus its
/// agreed operand/output layouts and referenced buffer slots.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FusedBody {
    /// The operand's ops, reduction coordinate bound to scalar slot 0 (JSON).
    prologue: String,
    /// The ops after the reduction, the same binding (JSON).
    epilogue: String,
    /// The operand's id (`read` returns it) and the reduction's id (`write`
    /// binds it).
    operand: String,
    reduction: String,
    /// CubeK reduction operation for this fused reduction.
    operation: ReduceOperation,
    /// True when the reduction result in the descriptor is `bool` (backed by
    /// `u32` at the CubeK boundary).
    bool_output: bool,
    /// Total descriptor buffers declared.
    total_buffers: usize,
    /// Unique descriptor buffer indices referenced by `prologue` (all read-only).
    prologue_buffers: Vec<usize>,
    /// Unique `(descriptor_buf_idx, writable)` referenced by `epilogue`.
    epilogue_buffers: Vec<(usize, bool)>,
    /// Output dimensions, outermost first, as Inductor's `xindex` decomposes.
    outer: Vec<usize>,
    /// Canonical physical input layout (unit dims first, then non-unit dims by
    /// descending stride so the contiguous stride-1 axis is innermost for
    /// CubeK's tile vectorization).
    input_shape: Vec<usize>,
    input_strides: Vec<usize>,
    /// Position of the reduction axis inside `input_shape`.
    reduce_axis: usize,
    /// Positions of Inductor's `outer` axes inside `input_shape`, in `outer`
    /// order.
    outer_axes: Vec<usize>,
    /// Dense row-major output strides for `output_shape()` (unit at `reduce_axis`).
    output_strides: Vec<usize>,
}

/// Collects unique `(buffer_index, writable)` pairs referenced by `ops`,
/// preserving first-seen order and marking a buffer writable if any `store` op
/// targets it.
fn referenced_buffers(ops: &[Value]) -> Vec<(usize, bool)> {
    let mut order: Vec<usize> = Vec::new();
    let mut writable: HashMap<usize, bool> = HashMap::new();
    for op in ops {
        if let Some(buf) = op
            .get("buffer")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
        {
            let is_store = op["op"].as_str() == Some("store");
            let entry = writable.entry(buf).or_insert_with(|| {
                order.push(buf);
                false
            });
            *entry |= is_store;
        }
    }
    order.into_iter().map(|b| (b, writable[&b])).collect()
}

impl FusedBody {
    /// Splits `descriptor` (a schema-3 reduction descriptor) over `layout`
    /// (`operand_layout.operand_layout`) into prologue and epilogue replay
    /// bodies.
    pub fn new(descriptor: &Value, layout: &Value) -> Result<Self, Error> {
        replay::validate(descriptor)?;
        let buffers = descriptor["buffers"].as_array().ok_or("buffers missing")?;
        if buffers.iter().any(|b| {
            b["access"] == "read_write" || b.get("partial_write") == Some(&Value::Bool(true))
        }) {
            return Err("fused reduce: read_write or partial_write buffers are not covered".into());
        }
        let total_buffers = buffers.len();
        if descriptor["scalars"]
            .as_array()
            .is_some_and(|s| !s.is_empty())
        {
            return Err("fused reduce: runtime scalars are not covered".into());
        }
        let ops = descriptor["ops"].as_array().ok_or("operations missing")?;
        if let Some(op) = ops.iter().find(|op| {
            matches!(
                op["op"].as_str(),
                Some(
                    "masked"
                        | "indirect"
                        | "reduction_component"
                        | "rand"
                        | "randn"
                        | "randint64"
                        | "load_seed"
                )
            )
        }) {
            return Err(format!("fused reduce: {} is not covered", op["op"]).into());
        }
        let reductions: Vec<_> = ops.iter().filter(|op| op["op"] == "reduction").collect();
        let [reduction] = reductions[..] else {
            return Err("fused reduce: exactly one reduction".into());
        };
        let rtype = reduction["reduction_type"]
            .as_str()
            .ok_or("fused reduce: reduction_type missing")?;
        let acc_dtype = reduction["accumulator_dtype"]
            .as_str()
            .ok_or("fused reduce: accumulator_dtype missing")?;
        let operation = match (rtype, acc_dtype) {
            ("any" | "sum" | "max", "bool") => ReduceOperation::Any,
            ("prod" | "min", "bool") => ReduceOperation::All,
            ("xor_sum", "bool") => ReduceOperation::BitXor,
            ("sum", acc) if acc != "bool" => ReduceOperation::Sum,
            ("prod", acc) if acc != "bool" => ReduceOperation::Prod,
            ("max", acc) if acc != "bool" => ReduceOperation::Max,
            ("min", acc) if acc != "bool" => ReduceOperation::Min,
            ("fmax", "float32" | "float64") => ReduceOperation::FMax,
            ("argmax", _) => ReduceOperation::ArgMax,
            ("argmin", _) => ReduceOperation::ArgMin,
            ("xor_sum", "int8" | "int16" | "int32" | "int64" | "uint8") => ReduceOperation::BitXor,
            _ => {
                return Err(
                    format!("fused reduce: unsupported reduction {rtype}/{acc_dtype}").into(),
                );
            }
        };
        let bool_output = reduction["dtype"].as_str() == Some("bool");
        let id = |op: &Value| op["id"].as_str().map(String::from);
        let by_id: HashMap<String, &Value> =
            ops.iter().filter_map(|op| Some((id(op)?, op))).collect();
        let operand = reduction["args"][0].as_str().ok_or("reduction operand")?;
        let mut closure = HashSet::new();
        let mut pending = vec![operand.to_string()];
        while let Some(name) = pending.pop() {
            if let Some(op) = by_id.get(&name)
                && closure.insert(name)
            {
                for a in op["args"].as_array().into_iter().flatten() {
                    pending.extend(a.as_str().map(String::from));
                }
            }
        }
        let reduction_id = id(reduction).ok_or("reduction id")?;
        let args = |op: &Value| -> Vec<String> {
            op["args"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|a| a.as_str().map(String::from))
                .collect()
        };
        // Ops of the operand that an op after the reduction reads too (Inductor
        // emits a shared constant or load once): replayed in the write as well,
        // unless they vary along the reduction.
        let mut shared = HashSet::new();
        let mut pending: Vec<String> = ops
            .iter()
            .filter(|op| id(op).is_none_or(|i| !closure.contains(&i) && i != reduction_id))
            .flat_map(args)
            .filter(|a| closure.contains(a))
            .collect();
        while let Some(name) = pending.pop() {
            if shared.insert(name.clone()) {
                pending.extend(args(by_id[&name]));
            }
        }
        if let Some(op) = shared.iter().map(|i| by_id[i]).find(|op| {
            op.get("index")
                .is_some_and(|i| i.to_string().contains(r#""op":"reduction""#))
        }) {
            return Err(format!(
                "fused reduce: an op after the reduction reads {}, which varies along it",
                op["id"]
            )
            .into());
        }
        let (mut prologue, mut epilogue) = (Vec::new(), Vec::new());
        for op in ops {
            match id(op) {
                Some(i) if closure.contains(&i) => {
                    if shared.contains(&i) {
                        epilogue.push(op.clone());
                    }
                    prologue.push(op.clone());
                }
                Some(i) if i == reduction_id => {}
                _ => epilogue.push(op.clone()),
            }
        }
        let prologue_refs = referenced_buffers(&prologue);
        if prologue_refs.iter().any(|&(_, w)| w) {
            return Err("fused reduce: store in reduction prologue is not supported".into());
        }
        let prologue_buffers: Vec<usize> = prologue_refs.into_iter().map(|(b, _)| b).collect();
        let epilogue_buffers = referenced_buffers(&epilogue);

        let dims = |part: &str, key: &str| -> Result<Vec<usize>, Error> {
            layout[part][key]
                .as_array()
                .ok_or("layout missing")?
                .iter()
                .map(|v| v.as_u64().map(|v| v as usize).ok_or("layout entry".into()))
                .collect()
        };
        let outer = dims("outer", "dims")?;
        let outer_strides = dims("outer", "strides")?;
        let (reduction_dims, reduction_strides) =
            (dims("reduction", "dims")?, dims("reduction", "strides")?);
        let ([extent], [step]) = (&reduction_dims[..], &reduction_strides[..]) else {
            return Err("fused reduce: one reduction dimension".into());
        };
        let raw_shape: Vec<usize> = outer.iter().copied().chain([*extent]).collect();
        let raw_strides: Vec<usize> = outer_strides.iter().copied().chain([*step]).collect();
        // Decoding an offset needs dimensions that don't overlap in memory.
        let mut asc: Vec<usize> = (0..raw_shape.len()).collect();
        asc.sort_by_key(|&a| raw_strides[a]);
        let mut span = 1;
        for &a in &asc {
            if raw_shape[a] > 1 && raw_strides[a] < span {
                return Err("fused reduce: the layout's dimensions overlap".into());
            }
            span = span.max(raw_strides[a] * raw_shape[a]);
        }
        // Order physical axes so non-unit axes run coarsest-stride-first with
        // the stride-1 axis innermost (last), matching CubeK's
        // `ReduceRoutineProblem::stated` vectorization contract for both row
        // and strided column reductions.
        let mut perm: Vec<usize> = (0..raw_shape.len()).collect();
        perm.sort_by_key(|&a| (raw_shape[a] > 1, std::cmp::Reverse(raw_strides[a]), a));
        let input_shape: Vec<usize> = perm.iter().map(|&a| raw_shape[a]).collect();
        let input_strides: Vec<usize> = perm.iter().map(|&a| raw_strides[a]).collect();
        let mut inv = vec![0usize; raw_shape.len()];
        for (new_pos, &orig) in perm.iter().enumerate() {
            inv[orig] = new_pos;
        }
        let reduce_axis = inv[outer.len()];
        let outer_axes: Vec<usize> = (0..outer.len()).map(|i| inv[i]).collect();
        let mut out_shape = input_shape.clone();
        out_shape[reduce_axis] = 1;
        let output_strides = Geometry::row_major(&out_shape).strides().to_vec();
        Ok(Self {
            prologue: Value::Array(replay::bind_reduction(&prologue, 0)).to_string(),
            epilogue: Value::Array(replay::bind_reduction(&epilogue, 0)).to_string(),
            operand: operand.into(),
            reduction: reduction_id,
            operation,
            bool_output,
            total_buffers,
            prologue_buffers,
            epilogue_buffers,
            outer,
            input_shape,
            input_strides,
            reduce_axis,
            outer_axes,
            output_strides,
        })
    }

    pub fn input_layout(&self) -> (Vec<usize>, Vec<usize>) {
        (self.input_shape.clone(), self.input_strides.clone())
    }

    pub fn output_layout(&self) -> (Vec<usize>, Vec<usize>) {
        let mut shape = self.input_shape.clone();
        shape[self.reduce_axis] = 1;
        (shape, self.output_strides.clone())
    }

    pub fn input_geometry(&self) -> Geometry {
        let axes: Vec<(usize, usize)> = self
            .input_shape
            .iter()
            .copied()
            .zip(self.input_strides.iter().copied())
            .collect();
        Geometry::new(&axes)
    }

    pub fn output_geometry(&self) -> Geometry {
        let (shape, strides) = self.output_layout();
        let axes: Vec<(usize, usize)> = shape.into_iter().zip(strides).collect();
        Geometry::new(&axes)
    }

    pub fn axis(&self) -> usize {
        self.reduce_axis
    }

    pub fn operation(&self) -> ReduceOperation {
        self.operation
    }

    fn read_mapping(&self) -> CoordMapping {
        CoordMapping {
            shape: self.input_shape.clone(),
            strides: self.input_strides.clone(),
            linear_axes: self.outer_axes.clone(),
            scalar_axes: vec![Some(self.reduce_axis)],
        }
    }

    fn write_mapping(&self) -> CoordMapping {
        let (shape, strides) = self.output_layout();
        CoordMapping {
            shape,
            strides,
            linear_axes: self.outer_axes.clone(),
            scalar_axes: vec![None],
        }
    }
}

/// The dtypes CubeK reduces with: the operand's (after the body's casts), the
/// reduction's accumulator and its output.
pub fn elements(descriptor: &Value, body: &FusedBody) -> Result<ReduceElements, Error> {
    let ops = descriptor["ops"].as_array().ok_or("operations missing")?;
    let find = |id: &str| {
        ops.iter()
            .find(|op| op["id"] == id)
            .ok_or_else(|| Error::from(format!("op {id} missing")))
    };
    let operand = find(&body.operand)?;
    let reduction = find(&body.reduction)?;
    let elem = |v: &Value| -> Result<ElemType, Error> {
        let name = v.as_str().ok_or("dtype missing")?;
        if name == "bool" {
            Ok(ElemType::UInt(UIntKind::U32))
        } else {
            replay::elem(name)
        }
    };
    Ok(ReduceElements {
        input: elem(&operand["dtype"])?,
        accumulator: elem(&reduction["accumulator_dtype"])?,
        out: elem(&reduction["dtype"])?,
    })
}

/// Whether `CUBECL_TORCH_FUSED_TRACE` asks for each launch's selected candidate
/// on stderr (read once).
fn trace() -> bool {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACE.get_or_init(|| std::env::var_os("CUBECL_TORCH_FUSED_TRACE").is_some())
}

/// Launches the fused reduce of `body` over `buffers` (descriptor-ordered
/// `(handle, elem, len)` tuples) using the chosen `cubek-reduce` `candidate`
/// and optional `workspace`.
pub fn launch(
    client: &Client,
    candidate: &ReduceCandidate,
    body: FusedBody,
    elements: ReduceElements,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    workspace: Option<ReduceWorkspace>,
) -> Result<(), String> {
    let mut tensors = ReduceTensors::unbound_io(
        client,
        body.input_geometry(),
        body.output_geometry(),
        body.axis(),
        body.operation,
        elements,
    );
    if let Some(ws) = workspace {
        tensors = tensors.with_workspace(ws);
    }

    if trace() {
        let (in_shape, in_strides) = body.input_layout();
        eprintln!(
            "cubecl_torch fused_reduce: input {in_shape:?}/{in_strides:?} candidate {}",
            candidate.name()
        );
    }

    // Build prologue buffer SequenceArg (occupying kernel buffer positions
    // 0..prologue_buffers.len()).
    let mut prologue_args = SequenceArg::<RecordedBuffer>::new();
    let mut prologue_pos: HashMap<usize, usize> = HashMap::new();
    for (local_i, &desc_idx) in body.prologue_buffers.iter().enumerate() {
        let (handle, elem, len) = &buffers[desc_idx];
        // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
        let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
        prologue_args.push((arg, *elem, false));
        prologue_pos.insert(desc_idx, local_i);
    }

    // Build epilogue buffer SequenceArg, aliasing any buffer already registered
    // in the prologue so CUDA never receives duplicate `__restrict__` pointers.
    let mut epilogue_args = SequenceArg::<RecordedBuffer>::new();
    let mut epilogue_slots = Vec::with_capacity(body.epilogue_buffers.len());
    for &(desc_idx, writable) in &body.epilogue_buffers {
        let (handle, elem, len) = &buffers[desc_idx];
        let arg = match prologue_pos.get(&desc_idx) {
            Some(&input_pos) => BufferArg::alias(input_pos, *len),
            // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
            None => unsafe { BufferArg::from_raw_parts(handle.clone(), *len) },
        };
        epilogue_args.push((arg, *elem, writable));
        epilogue_slots.push(desc_idx);
    }

    let read_mapping = body.read_mapping();
    let write_mapping = body.write_mapping();
    let total_buffers = body.total_buffers;
    let prologue_ops = body.prologue;
    let epilogue_ops = body.epilogue;
    let operand_id = body.operand;
    let reduction_id = body.reduction;
    let prologue_slots = body.prologue_buffers;
    let bool_output = body.bool_output;

    candidate
        .launch_unbound_to::<RecordedReadOperand, RecordedWriteDestination>(
            &tensors,
            move |unbound| {
                RecordedReadOperand::arg(
                    prologue_args,
                    unbound,
                    prologue_ops,
                    operand_id,
                    prologue_slots,
                    total_buffers,
                    read_mapping,
                )
            },
            move |unbound| RecordedWriteOperand::Unbound {
                buffers: epilogue_args,
                unbound: Box::new(unbound),
                ops_json: epilogue_ops,
                input_id: reduction_id,
                buffer_slots: epilogue_slots,
                total_buffers,
                mapping: write_mapping,
                bool_output,
                buffer_aligns: Vec::new(),
            },
        )
        .map_err(|e| format!("{e}"))
}

/// Reusable prepared fused reduction freezing the complete `RecordedReadOperand`
/// and `RecordedWriteDestination` compilation ABI (active buffer slots, aliasing
/// positions, dtypes, replay specs, and tile shapes/strides).
pub struct PreparedFusedReduce {
    launcher: PreparedReduceUnboundLaunch<RecordedReadOperand, RecordedWriteDestination>,
    declared_elems: Vec<ElemType>,
    min_buffer_lens: Vec<usize>,
    prologue_buffers: Vec<usize>,
    /// `(descriptor_buf_idx, writable, prologue_alias_pos)` in epilogue order.
    epilogue_buffers: Vec<(usize, bool, Option<usize>)>,
    read_spec: Arc<ReplayReadSpec>,
    write_spec: Arc<ReplayWriteSpec>,
    read_shape_u32: Vec<u32>,
    read_strides_u32: Vec<u32>,
    write_shape_u32: Vec<u32>,
    write_strides_u32: Vec<u32>,
}

impl PreparedFusedReduce {
    pub fn requires_workspace(&self) -> bool {
        self.launcher.requires_workspace()
    }

    pub fn declared_elems(&self) -> &[ElemType] {
        &self.declared_elems
    }

    /// Launches this prepared fused reduction against fresh runtime `buffers`
    /// (descriptor-ordered `(handle, elem, len)` tuples) and optional `workspace`.
    pub fn launch(
        &self,
        client: &Client,
        buffers: &[(cubecl::server::Handle, ElemType, usize)],
        workspace: Option<&ReduceWorkspace>,
    ) -> Result<(), String> {
        if buffers.len() != self.declared_elems.len() {
            return Err(format!(
                "prepared fused reduce: got {} buffers for {} declared",
                buffers.len(),
                self.declared_elems.len()
            ));
        }
        for (i, (((_, elem, len), expected), &min_len)) in buffers
            .iter()
            .zip(&self.declared_elems)
            .zip(&self.min_buffer_lens)
            .enumerate()
        {
            if elem != expected {
                return Err(format!(
                    "prepared fused reduce: buffer {i} element {elem:?} != prepared {expected:?}"
                ));
            }
            if *len < min_len {
                return Err(format!(
                    "prepared fused reduce: buffer {i} length {len} < prepared minimum {min_len}"
                ));
            }
        }
        let mut prologue_args = SequenceArg::<RecordedBuffer>::new();
        for &desc_idx in &self.prologue_buffers {
            let (handle, elem, len) = &buffers[desc_idx];
            // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
            let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
            prologue_args.push((arg, *elem, false));
        }
        let mut epilogue_args = SequenceArg::<RecordedBuffer>::new();
        for &(desc_idx, writable, alias_pos) in &self.epilogue_buffers {
            let (handle, elem, len) = &buffers[desc_idx];
            let arg = match alias_pos {
                Some(input_pos) => BufferArg::alias(input_pos, *len),
                // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
                None => unsafe { BufferArg::from_raw_parts(handle.clone(), *len) },
            };
            epilogue_args.push((arg, *elem, writable));
        }
        let input_arg = RecordedReadOperand::arg_prepared(
            prologue_args,
            &self.read_shape_u32,
            &self.read_strides_u32,
            Arc::clone(&self.read_spec),
        );
        let output_arg = RecordedWriteOperand::Prepared {
            buffers: epilogue_args,
            shape: self.write_shape_u32.clone(),
            strides: self.write_strides_u32.clone(),
            rank: self.write_shape_u32.len(),
            replay: Arc::clone(&self.write_spec),
        };
        // SAFETY: `input_arg` and `output_arg` reconstruct the exact frozen
        // `ReplayReadSpec`, `ReplayWriteSpec`, buffer sequence lengths, element
        // types, and alias positions that `self.launcher` was prepared with.
        unsafe {
            self.launcher
                .launch(client, input_arg, output_arg, workspace)
        }
        .map_err(|e| format!("{e}"))
    }
}

/// Prepares a reusable [`PreparedFusedReduce`] for `body` over initial
/// `buffers` and optional `workspace`.
pub fn prepare(
    client: &Client,
    candidate: &ReduceCandidate,
    body: &FusedBody,
    elements: ReduceElements,
    declared_elems: Vec<ElemType>,
    buffers: &[(cubecl::server::Handle, ElemType, usize)],
    workspace: Option<ReduceWorkspace>,
) -> Result<PreparedFusedReduce, String> {
    let mut tensors = ReduceTensors::unbound_io(
        client,
        body.input_geometry(),
        body.output_geometry(),
        body.axis(),
        body.operation,
        elements,
    );
    if let Some(ws) = workspace {
        tensors = tensors.with_workspace(ws);
    }

    let mut prologue_args = SequenceArg::<RecordedBuffer>::new();
    let mut prologue_pos: HashMap<usize, usize> = HashMap::new();
    for (local_i, &desc_idx) in body.prologue_buffers.iter().enumerate() {
        let (handle, elem, len) = &buffers[desc_idx];
        // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
        let arg = unsafe { BufferArg::from_raw_parts(handle.clone(), *len) };
        prologue_args.push((arg, *elem, false));
        prologue_pos.insert(desc_idx, local_i);
    }

    let mut epilogue_args = SequenceArg::<RecordedBuffer>::new();
    let mut epilogue_slots = Vec::with_capacity(body.epilogue_buffers.len());
    let mut epilogue_meta = Vec::with_capacity(body.epilogue_buffers.len());
    for &(desc_idx, writable) in &body.epilogue_buffers {
        let (handle, elem, len) = &buffers[desc_idx];
        let alias_pos = prologue_pos.get(&desc_idx).copied();
        let arg = match alias_pos {
            Some(input_pos) => BufferArg::alias(input_pos, *len),
            // SAFETY: caller guarantees `handle` covers `*len` elements of `*elem`.
            None => unsafe { BufferArg::from_raw_parts(handle.clone(), *len) },
        };
        epilogue_args.push((arg, *elem, writable));
        epilogue_slots.push(desc_idx);
        epilogue_meta.push((desc_idx, writable, alias_pos));
    }

    let read_mapping = body.read_mapping();
    let write_mapping = body.write_mapping();
    let total_buffers = body.total_buffers;
    let prologue_ops = body.prologue.clone();
    let epilogue_ops = body.epilogue.clone();
    let operand_id = body.operand.clone();
    let reduction_id = body.reduction.clone();
    let prologue_slots = body.prologue_buffers.clone();

    let mut captured_read: Option<(Arc<ReplayReadSpec>, Vec<u32>, Vec<u32>)> = None;
    let mut captured_write: Option<(Arc<ReplayWriteSpec>, Vec<u32>, Vec<u32>)> = None;

    let launcher = candidate
        .prepare_launch_unbound_to::<RecordedReadOperand, RecordedWriteDestination>(
            &tensors,
            |unbound| {
                let shape_u32: Vec<u32> = unbound
                    .geometry
                    .shape()
                    .iter()
                    .map(|&e| u32::try_from(e).expect("geometry extent fits u32"))
                    .collect();
                let strides_u32: Vec<u32> = unbound
                    .geometry
                    .strides()
                    .iter()
                    .map(|&s| u32::try_from(s).expect("geometry stride fits u32"))
                    .collect();
                let replay = Arc::new(ReplayReadSpec {
                    ops_json: prologue_ops,
                    result_id: operand_id,
                    buffer_slots: prologue_slots,
                    total_buffers,
                    mapping: read_mapping,
                    vector_size: unbound.vector_value_count,
                    spec: unbound.spec,
                });
                let arg = RecordedReadOperand::arg_prepared(
                    prologue_args,
                    &shape_u32,
                    &strides_u32,
                    Arc::clone(&replay),
                );
                captured_read = Some((replay, shape_u32, strides_u32));
                arg
            },
            |unbound| {
                let shape_u32: Vec<u32> = unbound
                    .geometry
                    .shape()
                    .iter()
                    .map(|&e| u32::try_from(e).expect("geometry extent fits u32"))
                    .collect();
                let strides_u32: Vec<u32> = unbound
                    .geometry
                    .strides()
                    .iter()
                    .map(|&s| u32::try_from(s).expect("geometry stride fits u32"))
                    .collect();
                let replay = Arc::new(ReplayWriteSpec {
                    ops_json: epilogue_ops,
                    input_id: reduction_id,
                    buffer_slots: epilogue_slots,
                    total_buffers,
                    mapping: write_mapping,
                    vector_size: unbound.vector_value_count,
                    spec: unbound.spec,
                    bool_output: body.bool_output,
                    buffer_aligns: Vec::new(),
                });
                let operand = RecordedWriteOperand::Prepared {
                    buffers: epilogue_args,
                    shape: shape_u32.clone(),
                    strides: strides_u32.clone(),
                    rank: shape_u32.len(),
                    replay: Arc::clone(&replay),
                };
                captured_write = Some((replay, shape_u32, strides_u32));
                operand
            },
        )
        .map_err(|e| format!("{e}"))?;

    let (read_spec, read_shape_u32, read_strides_u32) =
        captured_read.ok_or_else(|| "fused prepare did not capture read spec".to_string())?;
    let (write_spec, write_shape_u32, write_strides_u32) =
        captured_write.ok_or_else(|| "fused prepare did not capture write spec".to_string())?;

    let min_buffer_lens: Vec<usize> = buffers.iter().map(|&(_, _, len)| len).collect();

    Ok(PreparedFusedReduce {
        launcher,
        declared_elems,
        min_buffer_lens,
        prologue_buffers: body.prologue_buffers.clone(),
        epilogue_buffers: epilogue_meta,
        read_spec,
        write_spec,
        read_shape_u32,
        read_strides_u32,
        write_shape_u32,
        write_strides_u32,
    })
}
