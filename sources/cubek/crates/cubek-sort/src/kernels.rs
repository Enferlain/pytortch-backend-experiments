use cubecl::prelude::*;

use crate::program::SortProgram;

/// Computes exact bitonic swap predicate matching `triton_helpers._compare_and_swap_with_index`:
/// - Invalid lanes (`valid == 0`) sort strictly AFTER all valid lanes (`valid == 1`) in the
///   final global order (`cond = (!left_valid && right_valid) || ((left_valid == right_valid) && cond_val)`).
/// - `swap = cond ^ flip` consistently reverses comparisons for alternating bitonic halves.
#[cube]
fn should_swap<P: SortProgram>(
    arg: &mut P::Arg,
    left_v0: u32,
    left_v1: u32,
    left_i0: u32,
    left_i1: u32,
    left_valid: bool,
    right_v0: u32,
    right_v1: u32,
    right_i0: u32,
    right_i1: u32,
    right_valid: bool,
    flip: bool,
    #[comptime] stable: bool,
    #[comptime] descending: bool,
) -> bool {
    let cond = if left_valid != right_valid {
        !left_valid && right_valid
    } else if left_valid {
        P::compare_after(
            arg, left_v0, left_v1, left_i0, left_i1, right_v0, right_v1, right_i0, right_i1,
            stable, descending,
        )
    } else {
        false
    };
    cond != flip
}

/// Persistent single-cube cooperative `(value, index)` bitonic merge-sort kernel (F04).
///
/// Ownership mapping: `pos(tid, e) = tid * E + e` for `tid in 0..cube_dim_x-1`, `e in 0..E-1`.
/// - `stride < E`: register-local compare-exchange
/// - `E <= stride < E * W`: intra-plane `plane_shuffle_xor`
/// - `stride >= E * W`: warp-uniform half-active shared-memory exchange
///
/// Uses rolled runtime `stage` and `stride` loops (keeping only the per-thread `e in 0..E`
/// register indexing unrolled) so NVRTC compiles in milliseconds and keeps register arrays
/// completely unspilled even for `stable=true`, 64-bit dtypes, and `P = 4096`.
#[cube(launch)]
pub fn bitonic_sort_kernel<P: SortProgram>(
    arg: &mut P::Arg,
    outer_numel: usize,
    sort_extent: usize,
    #[comptime] plane_dim: u32,
    #[comptime] padded_extent: usize,
    #[comptime] n_dims: usize,
    #[comptime] cube_dim_x: u32,
    #[comptime] items_per_thread: usize,
    #[comptime] value_u32_words: usize,
    #[comptime] index_u32_words: usize,
    #[comptime] needs_shared_memory: bool,
    #[comptime] stable: bool,
    #[comptime] descending: bool,
) {
    let row = CUBE_POS_X as usize;
    if row >= outer_numel || sort_extent == 0usize {
        terminate!();
    }

    let tid = UNIT_POS_X;
    let plane_id = tid / comptime!(plane_dim);
    let lane = tid % comptime!(plane_dim);
    let cross_threshold = comptime!(items_per_thread * plane_dim as usize);
    let zero_u32 = 0u32.runtime();

    // Per-thread register arrays for E owned elements (`pos(tid, e) = tid * E + e`).
    let mut val_lo = Array::<u32>::new(comptime!(items_per_thread));
    let mut val_hi = Array::<u32>::new(comptime!(items_per_thread));
    let mut idx_lo = Array::<u32>::new(comptime!(items_per_thread));
    let mut idx_hi = Array::<u32>::new(comptime!(items_per_thread));
    let mut valid_arr = Array::<u32>::new(comptime!(items_per_thread));
    let mut carries = Sequence::<P::Carry>::new();

    // Shared memory buffers (size 1 dummy when `needs_shared_memory == false`).
    let smem_val_len = comptime!(if needs_shared_memory {
        padded_extent * value_u32_words
    } else {
        1usize
    });
    let smem_idx_len = comptime!(if needs_shared_memory {
        padded_extent * index_u32_words
    } else {
        1usize
    });
    let smem_valid_len = comptime!(if needs_shared_memory {
        padded_extent
    } else {
        1usize
    });
    let mut smem_val = Shared::<[u32]>::new_slice(smem_val_len);
    let mut smem_idx = Shared::<[u32]>::new_slice(smem_idx_len);
    let mut smem_valid = Shared::<[u8]>::new_slice(smem_valid_len);

    // Stage 0: load prologue into blocked per-thread registers.
    #[unroll]
    for e in 0..comptime!(items_per_thread) {
        let pos = (tid as usize) * comptime!(items_per_thread) + e;
        let mut v0 = 0u32;
        let mut v1 = 0u32;
        let mut i0 = 0u32;
        let mut i1 = 0u32;
        let mut vld = 0u32;
        let mut c = P::zero_carry(arg);
        if pos < sort_extent {
            let (lv0, lv1, li0, li1, lc) = P::load_prologue(arg, row, pos);
            v0 = lv0;
            v1 = lv1;
            i0 = li0;
            i1 = li1;
            vld = 1u32;
            c = lc;
        }
        val_lo[e] = v0;
        if comptime!(value_u32_words == 2) {
            val_hi[e] = v1;
        }
        idx_lo[e] = i0;
        if comptime!(index_u32_words == 2) {
            idx_hi[e] = i1;
        }
        valid_arr[e] = vld;
        carries.push(c);
    }

    // Stages 1..=n_dims: bitonic merge-sort over `padded_extent = 2^n_dims`.
    if comptime!(n_dims > 0) {
        let mut stage = 1usize;
        while stage <= comptime!(n_dims) {
            let alternating = stage < comptime!(n_dims);
            let mut stride = 1usize << (stage - 1usize);

            // Regime 3 (cross-plane, `stride >= E * W`): warp-uniform half-active smem exchange.
            if comptime!(needs_shared_memory) && stride >= comptime!(cross_threshold) {
                #[unroll]
                for e in 0..comptime!(items_per_thread) {
                    let pos = (tid as usize) * comptime!(items_per_thread) + e;
                    if comptime!(value_u32_words == 2) {
                        smem_val[pos * 2usize] = val_lo[e];
                        smem_val[pos * 2usize + 1usize] = val_hi[e];
                    } else {
                        smem_val[pos] = val_lo[e];
                    }
                    if comptime!(index_u32_words == 2) {
                        smem_idx[pos * 2usize] = idx_lo[e];
                        smem_idx[pos * 2usize + 1usize] = idx_hi[e];
                    } else {
                        smem_idx[pos] = idx_lo[e];
                    }
                    smem_valid[pos] = valid_arr[e] as u8;
                }
                sync_cube();

                while stride >= comptime!(cross_threshold) {
                    let plane_bit = stride / comptime!(cross_threshold);
                    if ((plane_id as usize) & plane_bit) == 0usize {
                        #[unroll]
                        for e in 0..comptime!(items_per_thread) {
                            let lo = (tid as usize) * comptime!(items_per_thread) + e;
                            let hi = lo | stride;
                            let flip = alternating && (((lo >> stage) & 1usize) != 0usize);

                            let lv0 = if comptime!(value_u32_words == 2) {
                                smem_val[lo * 2usize]
                            } else {
                                smem_val[lo]
                            };
                            let lv1 = if comptime!(value_u32_words == 2) {
                                smem_val[lo * 2usize + 1usize]
                            } else {
                                zero_u32
                            };
                            let li0 = if comptime!(index_u32_words == 2) {
                                smem_idx[lo * 2usize]
                            } else {
                                smem_idx[lo]
                            };
                            let li1 = if comptime!(index_u32_words == 2) {
                                smem_idx[lo * 2usize + 1usize]
                            } else {
                                zero_u32
                            };
                            let lvld = smem_valid[lo] != 0u8;

                            let rv0 = if comptime!(value_u32_words == 2) {
                                smem_val[hi * 2usize]
                            } else {
                                smem_val[hi]
                            };
                            let rv1 = if comptime!(value_u32_words == 2) {
                                smem_val[hi * 2usize + 1usize]
                            } else {
                                zero_u32
                            };
                            let ri0 = if comptime!(index_u32_words == 2) {
                                smem_idx[hi * 2usize]
                            } else {
                                smem_idx[hi]
                            };
                            let ri1 = if comptime!(index_u32_words == 2) {
                                smem_idx[hi * 2usize + 1usize]
                            } else {
                                zero_u32
                            };
                            let rvld = smem_valid[hi] != 0u8;

                            if should_swap::<P>(
                                arg, lv0, lv1, li0, li1, lvld, rv0, rv1, ri0, ri1, rvld, flip,
                                stable, descending,
                            ) {
                                if comptime!(value_u32_words == 2) {
                                    smem_val[lo * 2usize] = rv0;
                                    smem_val[lo * 2usize + 1usize] = rv1;
                                    smem_val[hi * 2usize] = lv0;
                                    smem_val[hi * 2usize + 1usize] = lv1;
                                } else {
                                    smem_val[lo] = rv0;
                                    smem_val[hi] = lv0;
                                }
                                if comptime!(index_u32_words == 2) {
                                    smem_idx[lo * 2usize] = ri0;
                                    smem_idx[lo * 2usize + 1usize] = ri1;
                                    smem_idx[hi * 2usize] = li0;
                                    smem_idx[hi * 2usize + 1usize] = li1;
                                } else {
                                    smem_idx[lo] = ri0;
                                    smem_idx[hi] = li0;
                                }
                                smem_valid[lo] = if rvld { 1u8 } else { 0u8 };
                                smem_valid[hi] = if lvld { 1u8 } else { 0u8 };
                            }
                        }
                    }
                    sync_cube();
                    stride >>= 1usize;
                }

                // Reload registers after finishing cross-plane strides for this stage.
                #[unroll]
                for e in 0..comptime!(items_per_thread) {
                    let pos = (tid as usize) * comptime!(items_per_thread) + e;
                    if comptime!(value_u32_words == 2) {
                        val_lo[e] = smem_val[pos * 2usize];
                        val_hi[e] = smem_val[pos * 2usize + 1usize];
                    } else {
                        val_lo[e] = smem_val[pos];
                    }
                    if comptime!(index_u32_words == 2) {
                        idx_lo[e] = smem_idx[pos * 2usize];
                        idx_hi[e] = smem_idx[pos * 2usize + 1usize];
                    } else {
                        idx_lo[e] = smem_idx[pos];
                    }
                    valid_arr[e] = smem_valid[pos] as u32;
                }
                // Ensure all warps finish reading smem before a subsequent stage reuses it.
                if alternating {
                    sync_cube();
                }
            }

            // Regime 2 (intra-plane, `E <= stride < E * W`): `plane_shuffle_xor` (zero barriers).
            while stride >= comptime!(items_per_thread) {
                let lane_xor = (stride / comptime!(items_per_thread)) as u32;
                let is_hi = (lane & lane_xor) != 0u32;

                #[unroll]
                for e in 0..comptime!(items_per_thread) {
                    let pos = (tid as usize) * comptime!(items_per_thread) + e;
                    let flip = alternating && (((pos >> stage) & 1usize) != 0usize);

                    let mv0 = val_lo[e];
                    let mv1 = if comptime!(value_u32_words == 2) {
                        val_hi[e]
                    } else {
                        zero_u32
                    };
                    let mi0 = idx_lo[e];
                    let mi1 = if comptime!(index_u32_words == 2) {
                        idx_hi[e]
                    } else {
                        zero_u32
                    };
                    let mvld_u32 = valid_arr[e];

                    let pv0 = plane_shuffle_xor(mv0, lane_xor);
                    let pv1 = if comptime!(value_u32_words == 2) {
                        plane_shuffle_xor(mv1, lane_xor)
                    } else {
                        zero_u32
                    };
                    let pi0 = plane_shuffle_xor(mi0, lane_xor);
                    let pi1 = if comptime!(index_u32_words == 2) {
                        plane_shuffle_xor(mi1, lane_xor)
                    } else {
                        zero_u32
                    };
                    let pvld_u32 = plane_shuffle_xor(mvld_u32, lane_xor);

                    let lv0 = if is_hi { pv0 } else { mv0 };
                    let lv1 = if is_hi { pv1 } else { mv1 };
                    let li0 = if is_hi { pi0 } else { mi0 };
                    let li1 = if is_hi { pi1 } else { mi1 };
                    let lvld = (if is_hi { pvld_u32 } else { mvld_u32 }) != 0u32;

                    let rv0 = if is_hi { mv0 } else { pv0 };
                    let rv1 = if is_hi { mv1 } else { pv1 };
                    let ri0 = if is_hi { mi0 } else { pi0 };
                    let ri1 = if is_hi { mi1 } else { pi1 };
                    let rvld = (if is_hi { mvld_u32 } else { pvld_u32 }) != 0u32;

                    if should_swap::<P>(
                        arg, lv0, lv1, li0, li1, lvld, rv0, rv1, ri0, ri1, rvld, flip, stable,
                        descending,
                    ) {
                        val_lo[e] = pv0;
                        if comptime!(value_u32_words == 2) {
                            val_hi[e] = pv1;
                        }
                        idx_lo[e] = pi0;
                        if comptime!(index_u32_words == 2) {
                            idx_hi[e] = pi1;
                        }
                        valid_arr[e] = pvld_u32;
                    }
                }
                stride >>= 1usize;
            }

            // Regime 1 (register-local, `stride < E`): compile-time pair indices keep arrays in registers.
            if comptime!(items_per_thread > 1) {
                let local_steps = comptime!(items_per_thread.trailing_zeros() as usize);
                #[unroll]
                for local_step_rev in 0..comptime!(local_steps) {
                    let local_stride = comptime!(1usize << (local_steps - 1 - local_step_rev));
                    if stride >= comptime!(local_stride) {
                        #[unroll]
                        for e in 0..comptime!(items_per_thread) {
                            if comptime!((e & local_stride) == 0) {
                                let lo_e = comptime!(e);
                                let hi_e = comptime!(e | local_stride);
                                let pos = (tid as usize) * comptime!(items_per_thread) + lo_e;
                                let flip = alternating && (((pos >> stage) & 1usize) != 0usize);

                                let lv0 = val_lo[lo_e];
                                let lv1 = if comptime!(value_u32_words == 2) {
                                    val_hi[lo_e]
                                } else {
                                    zero_u32
                                };
                                let li0 = idx_lo[lo_e];
                                let li1 = if comptime!(index_u32_words == 2) {
                                    idx_hi[lo_e]
                                } else {
                                    zero_u32
                                };
                                let lvld = valid_arr[lo_e] != 0u32;

                                let rv0 = val_lo[hi_e];
                                let rv1 = if comptime!(value_u32_words == 2) {
                                    val_hi[hi_e]
                                } else {
                                    zero_u32
                                };
                                let ri0 = idx_lo[hi_e];
                                let ri1 = if comptime!(index_u32_words == 2) {
                                    idx_hi[hi_e]
                                } else {
                                    zero_u32
                                };
                                let rvld = valid_arr[hi_e] != 0u32;

                                if should_swap::<P>(
                                    arg, lv0, lv1, li0, li1, lvld, rv0, rv1, ri0, ri1, rvld, flip,
                                    stable, descending,
                                ) {
                                    val_lo[lo_e] = rv0;
                                    val_lo[hi_e] = lv0;
                                    if comptime!(value_u32_words == 2) {
                                        val_hi[lo_e] = rv1;
                                        val_hi[hi_e] = lv1;
                                    }
                                    idx_lo[lo_e] = ri0;
                                    idx_lo[hi_e] = li0;
                                    if comptime!(index_u32_words == 2) {
                                        idx_hi[lo_e] = ri1;
                                        idx_hi[hi_e] = li1;
                                    }
                                    valid_arr[lo_e] = if rvld { 1u32 } else { 0u32 };
                                    valid_arr[hi_e] = if lvld { 1u32 } else { 0u32 };
                                }
                            }
                        }
                    }
                }
            }

            stage += 1usize;
        }
    }

    // Final stage: store sorted valid elements (`0..sort_extent`) through epilogue.
    let _ = comptime!(cube_dim_x);
    #[unroll]
    for e in 0..comptime!(items_per_thread) {
        let pos = (tid as usize) * comptime!(items_per_thread) + e;
        if pos < sort_extent {
            let v0 = val_lo[e];
            let v1 = if comptime!(value_u32_words == 2) {
                val_hi[e]
            } else {
                zero_u32
            };
            let i0 = idx_lo[e];
            let i1 = if comptime!(index_u32_words == 2) {
                idx_hi[e]
            } else {
                zero_u32
            };
            let c = carries.index(e).clone();
            P::store_epilogue(arg, row, pos, v0, v1, i0, i1, c);
        }
    }
}
