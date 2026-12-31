use cubecl::client::Client;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Geometry;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::ElemAlignment;

/// The output side of a convolution: either a bound materialized tensor or an unbound external
/// sink described by logical [`Geometry`].
#[derive(Clone)]
pub enum ConvOutput {
    Bound(TensorBinding),
    Sink(Geometry),
}

impl ConvOutput {
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Bound(t) => &t.shape,
            Self::Sink(g) => g.shape(),
        }
    }

    pub fn strides(&self) -> &[usize] {
        match self {
            Self::Bound(t) => &t.strides,
            Self::Sink(g) => g.strides(),
        }
    }

    pub fn alignment(&self) -> ElemAlignment {
        match self {
            Self::Bound(t) => ElemAlignment::from(t),
            Self::Sink(g) => ElemAlignment::new(g.shape(), g.strides()),
        }
    }

    pub fn start_bytes(&self) -> u64 {
        match self {
            Self::Bound(t) => t.handle.offset_start.unwrap_or(0),
            Self::Sink(_) => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.shape().contains(&0)
    }

    pub fn geometry(&self) -> Geometry {
        match self {
            Self::Bound(t) => Geometry::from(t),
            Self::Sink(g) => g.clone(),
        }
    }

    pub fn into_bound(self) -> Result<TensorBinding, Decline> {
        match self {
            Self::Bound(t) => Ok(t),
            Self::Sink(_) => Err(Decline::Unserved {
                why: "cubek-convolution: sink output cannot bind as a materialized tensor",
            }),
        }
    }
}

/// The buffers of one convolution and their client, by the role each plays in the contraction.
#[derive(Clone)]
pub struct ConvOperands {
    pub client: Client,
    pub input: TensorBinding,
    pub rhs: TensorBinding,
    pub out: ConvOutput,
    pub bias: Option<TensorBinding>,
}

impl ConvOperands {
    /// Whether the output holds no element, so a launch has nothing to compute.
    pub fn writes_nothing(&self) -> bool {
        self.out.is_empty()
    }
}
