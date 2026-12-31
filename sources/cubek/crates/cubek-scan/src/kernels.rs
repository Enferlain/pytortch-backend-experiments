use cubecl::ir::dialect::synchronization::{MemoryOrder, SyncScope};
use cubecl::prelude::*;

use crate::problem::StatusFormat;
use crate::program::ScanProgram;

/// Cooperative intra-plane Hillis-Steele inclusive scan across `plane_dim` lanes
/// assuming valid lanes form a contiguous prefix `[0 .. n_valid_lanes)` (no holes).
///
/// Because every lane `lane - delta < lane` is guaranteed valid whenever `lane` is valid,
/// no validity bits need to be shuffled or branched through `combine_opt`, halving
/// warp shuffle traffic and register pressure.
///
/// Returns `(plane_incl, thread_excl)` where `thread_excl` is valid iff `lane > 0 && init_valid`.
#[cube]
fn plane_scan_contiguous_steps<P: ScanProgram>(
    arg: &mut P::Arg,
    init_valid: bool,
    init_item: P::Item,
    lane: u32,
    #[comptime] steps: u32,
) -> (P::Item, P::Item) {
    let mut incl_item = init_item;
    let mut delta = 1u32;
    #[unroll]
    for _ in 0..comptime!(steps) {
        let peer_item = P::shuffle_up(arg, incl_item.clone(), delta);
        if init_valid && lane >= delta {
            incl_item = P::combine(arg, peer_item, incl_item.clone());
        }
        delta *= 2u32;
    }
    let te_item = P::shuffle_up(arg, incl_item.clone(), 1u32);
    (incl_item, te_item)
}

#[cube]
fn plane_scan_contiguous<P: ScanProgram>(
    arg: &mut P::Arg,
    init_valid: bool,
    init_item: P::Item,
    lane: u32,
    #[comptime] plane_dim: u32,
) -> (P::Item, P::Item) {
    plane_scan_contiguous_steps::<P>(
        arg,
        init_valid,
        init_item,
        lane,
        comptime!(plane_dim.ilog2()),
    )
}

/// Cross-plane shared-memory prefix scan returning `(plane_excl, tile_total)` with
/// explicit Barrier 1, Barrier 2, and optional Barrier 3 before shared-memory reuse (F03).
///
/// `valid_threads` must satisfy `1 <= valid_threads <= num_planes * plane_dim`.
/// `needs_reuse_barrier` and `read_tile_total` MUST be cube-uniform across all threads.
/// `plane_excl` is valid iff `plane_id > 0 && (plane_id as usize) < valid_planes`.
#[cube]
fn cross_plane_prefix<P: ScanProgram>(
    arg: &mut P::Arg,
    plane_incl: P::Item,
    plane_id: u32,
    lane: u32,
    valid_threads: u32,
    smem: &mut Shared<[u32]>,
    #[comptime] plane_dim: u32,
    #[comptime] num_planes: usize,
    #[comptime] item_u32_words: usize,
    needs_reuse_barrier: bool,
    read_tile_total: bool,
) -> (P::Item, P::Item) {
    let mut plane_excl = P::zero_item(arg);
    let mut tile_total = P::zero_item(arg);

    if comptime!(num_planes == 1) {
        // Single plane: zero cross-plane shared memory or barriers required.
        let last_lane = valid_threads - 1u32;
        if read_tile_total {
            if lane == last_lane {
                P::write_shared(arg, smem, 0usize, plane_incl);
            }
            sync_cube();
            tile_total = P::read_shared(arg, smem, 0usize);
            if needs_reuse_barrier {
                sync_cube();
            }
        }
    } else {
        let slot_words = comptime!(item_u32_words);
        let excl_offset = comptime!(num_planes * item_u32_words);
        let total_offset = comptime!(num_planes * 2 * item_u32_words);
        let valid_planes = (valid_threads + comptime!(plane_dim - 1)) / comptime!(plane_dim);

        let plane_start = plane_id * comptime!(plane_dim);
        if valid_threads > plane_start {
            let rem_in_plane = valid_threads - plane_start;
            let last_lane = if rem_in_plane >= comptime!(plane_dim) {
                comptime!(plane_dim - 1)
            } else {
                rem_in_plane - 1u32
            };
            if lane == last_lane {
                let base = (plane_id as usize) * slot_words;
                P::write_shared(arg, smem, base, plane_incl);
            }
        }

        // Barrier 1: publish per-plane totals to plane 0.
        sync_cube();

        if plane_id == 0u32 {
            let has_plane = lane < valid_planes;
            let mut p_item = P::zero_item(arg);
            if has_plane {
                let base = (lane as usize) * slot_words;
                p_item = P::read_shared(arg, smem, base);
            }
            let plane0_steps = comptime!((num_planes.next_power_of_two() as u32).ilog2());
            let (pincl_i, pexcl_i) =
                plane_scan_contiguous_steps::<P>(arg, has_plane, p_item, lane, plane0_steps);
            if has_plane {
                let ebase = excl_offset + (lane as usize) * slot_words;
                P::write_shared(arg, smem, ebase, pexcl_i);
            }
            if lane == valid_planes - 1u32 {
                P::write_shared(arg, smem, total_offset, pincl_i);
            }
        }

        // Barrier 2: publish plane exclusive prefixes and tile total to all threads.
        sync_cube();

        if plane_id > 0u32 && plane_id < valid_planes {
            let my_ebase = excl_offset + (plane_id as usize) * slot_words;
            plane_excl = P::read_shared(arg, smem, my_ebase);
        }
        if read_tile_total {
            tile_total = P::read_shared(arg, smem, total_offset);
        }

        // Barrier 3: ensure all threads finish reading shared memory before any next tile reuses it.
        if needs_reuse_barrier {
            sync_cube();
        }
    }

    (plane_excl, tile_total)
}

/// Exact four-level ordered prefix composition (F03):
/// `prev_tile_carry -> preceding_plane_excl -> preceding_thread_excl`.
#[cube]
fn compose_three_level_prefix<P: ScanProgram>(
    arg: &mut P::Arg,
    carry_valid: bool,
    carry_item: P::Item,
    plane_excl_valid: bool,
    plane_excl: P::Item,
    thread_excl_valid: bool,
    thread_excl: P::Item,
) -> (bool, P::Item) {
    let mut fp_v = carry_valid;
    let mut fp_i = carry_item;
    if plane_excl_valid {
        if fp_v {
            fp_i = P::combine(arg, fp_i.clone(), plane_excl.clone());
        } else {
            fp_i = plane_excl.clone();
            fp_v = true;
        }
    }
    if thread_excl_valid {
        if fp_v {
            fp_i = P::combine(arg, fp_i.clone(), thread_excl.clone());
        } else {
            fp_i = thread_excl.clone();
            fp_v = true;
        }
    }
    (fp_v, fp_i)
}

/// Single-cube cooperative inclusive scan kernel (`ScanMode::SingleCube`).
///
/// One cube owns one outer row (`row = CUBE_POS_X as usize`) and sweeps tiles
/// `0, TILE, 2*TILE, ...` with exact four-level ordered prefix composition (F03):
/// `prev_tile_carry -> preceding_plane_prefix -> preceding_thread_excl_prefix -> local[e]`.
#[cube(launch)]
pub fn single_cube_scan_kernel<P: ScanProgram>(
    arg: &mut P::Arg,
    outer_numel: usize,
    scan_extent: usize,
    #[comptime] plane_dim: u32,
    #[comptime] cube_dim_x: u32,
    #[comptime] items_per_thread: usize,
    #[comptime] item_u32_words: usize,
) {
    let row = CUBE_POS_X as usize;
    if row >= outer_numel || scan_extent == 0usize {
        terminate!();
    }

    let tid = UNIT_POS_X;
    let plane_id = tid / comptime!(plane_dim);
    let lane = tid % comptime!(plane_dim);
    let num_planes = comptime!((cube_dim_x / plane_dim) as usize);
    let tile_size = comptime!(cube_dim_x as usize * items_per_thread);
    let smem_len = comptime!((num_planes * 2 + 1) * item_u32_words);
    let mut smem = Shared::<[u32]>::new_slice(smem_len);
    let transpose_len = comptime!(if items_per_thread > 1 {
        (tile_size + (tile_size >> 5) + 1) * item_u32_words
    } else {
        1usize
    });
    let mut tile_smem = Shared::<[u32]>::new_slice(transpose_len);

    let mut carry_valid = false;
    let mut carry_item = P::zero_item(arg);

    let mut tile_base = 0usize;
    while tile_base < scan_extent {
        let rem = scan_extent - tile_base;
        let has_next_tile = rem > tile_size;
        let full_tile = rem >= tile_size;
        let valid_threads = if full_tile {
            comptime!(cube_dim_x)
        } else {
            ((rem + comptime!(items_per_thread - 1)) / comptime!(items_per_thread)) as u32
        };
        let acc_valid = tid < valid_threads;

        // Stage 1: coalesced striped load + bank-conflict-free transpose (when E > 1) + local scan.
        let mut local_items = Sequence::<P::Item>::new();
        let mut local_carries = Sequence::<P::Carry>::new();
        let mut acc_item = P::zero_item(arg);

        if comptime!(items_per_thread > 1) {
            #[unroll]
            for e in 0..comptime!(items_per_thread) {
                let p_striped = e * comptime!(cube_dim_x as usize) + tid as usize;
                let col = tile_base + p_striped;
                let mut carry_e = P::zero_carry(arg);
                if full_tile || col < scan_extent {
                    let (val, carry) = P::load_prologue(arg, row, col);
                    let sbase = (p_striped + (p_striped >> 5usize)) * comptime!(item_u32_words);
                    P::write_shared(arg, &mut tile_smem, sbase, val);
                    carry_e = carry;
                }
                local_carries.push(carry_e);
            }
            sync_cube();
            #[unroll]
            for e in 0..comptime!(items_per_thread) {
                let p_blocked = (tid as usize) * comptime!(items_per_thread) + e;
                let col = tile_base + p_blocked;
                let mut item_e = P::zero_item(arg);
                if full_tile || col < scan_extent {
                    let sbase = (p_blocked + (p_blocked >> 5usize)) * comptime!(item_u32_words);
                    let val = P::read_shared(arg, &mut tile_smem, sbase);
                    if comptime!(e == 0) {
                        acc_item = val;
                    } else {
                        acc_item = P::combine(arg, acc_item.clone(), val);
                    }
                    item_e = acc_item.clone();
                }
                local_items.push(item_e);
            }
            if comptime!(num_planes == 1) {
                sync_cube();
            }
        } else {
            let col = tile_base + tid as usize;
            let mut item_e = P::zero_item(arg);
            let mut carry_e = P::zero_carry(arg);
            if full_tile || col < scan_extent {
                let (val, carry) = P::load_prologue(arg, row, col);
                acc_item = val;
                item_e = acc_item.clone();
                carry_e = carry;
            }
            local_items.push(item_e);
            local_carries.push(carry_e);
        }

        // Stage 2: intra-plane Hillis-Steele inclusive scan & preceding-thread exclusive prefix.
        let (plane_incl, thread_excl) =
            plane_scan_contiguous::<P>(arg, acc_valid, acc_item, lane, plane_dim);

        // Stage 3: cross-plane shared-memory prefix + tile total + conditional reuse barrier.
        let (plane_excl, tile_total) = cross_plane_prefix::<P>(
            arg,
            plane_incl,
            plane_id,
            lane,
            valid_threads,
            &mut smem,
            plane_dim,
            num_planes,
            item_u32_words,
            has_next_tile,
            has_next_tile,
        );

        // Stage 4: exact four-level ordered composition + coalesced striped epilogue/store.
        let (fp_v, fp_i) = compose_three_level_prefix::<P>(
            arg,
            carry_valid,
            carry_item.clone(),
            acc_valid && plane_id > 0u32,
            plane_excl,
            acc_valid && lane > 0u32,
            thread_excl,
        );

        if comptime!(items_per_thread > 1) {
            #[unroll]
            for e in 0..comptime!(items_per_thread) {
                let p_blocked = (tid as usize) * comptime!(items_per_thread) + e;
                let col = tile_base + p_blocked;
                if full_tile || col < scan_extent {
                    let local_e = local_items.index(e).clone();
                    let mut final_e = local_e.clone();
                    if fp_v {
                        final_e = P::combine(arg, fp_i.clone(), local_e);
                    }
                    let sbase = (p_blocked + (p_blocked >> 5usize)) * comptime!(item_u32_words);
                    P::write_shared(arg, &mut tile_smem, sbase, final_e);
                }
            }
            sync_cube();
            #[unroll]
            for e in 0..comptime!(items_per_thread) {
                let p_striped = e * comptime!(cube_dim_x as usize) + tid as usize;
                let col = tile_base + p_striped;
                if full_tile || col < scan_extent {
                    let sbase = (p_striped + (p_striped >> 5usize)) * comptime!(item_u32_words);
                    let final_e = P::read_shared(arg, &mut tile_smem, sbase);
                    let carry_e = local_carries.index(e).clone();
                    P::store_epilogue(arg, row, col, final_e, carry_e);
                }
            }
            if has_next_tile {
                sync_cube();
            }
        } else {
            let col = tile_base + tid as usize;
            if full_tile || col < scan_extent {
                let local_e = local_items.index(0usize).clone();
                let carry_e = local_carries.index(0usize).clone();
                let mut final_e = local_e.clone();
                if fp_v {
                    final_e = P::combine(arg, fp_i.clone(), local_e);
                }
                P::store_epilogue(arg, row, col, final_e, carry_e);
            }
        }

        // Update inter-tile carry for next tile.
        if has_next_tile {
            if carry_valid {
                carry_item = P::combine(arg, carry_item.clone(), tile_total.clone());
            } else {
                carry_item = tile_total.clone();
                carry_valid = true;
            }
        }
        tile_base += tile_size;
    }
}

/// Decoupled-lookback multi-block `SplitScan` kernel (`ScanMode::SplitDecoupledLookback`, `K == 1`).
///
/// Forward progress (F01): assigns logical `tile_id` dynamically on CTA entry via
/// `workspace[row].fetch_add(1u64)` so every logical predecessor `0..tile_id-1` is
/// already resident on an SM before `tile_id` enters lookback.
///
/// Memory model (F02):
/// - `StatusFormat::Packed32`: single `Atomic<u64>` word packing `(payload_u32 << 32) | flag`.
/// - `StatusFormat::Split64`: three `Atomic<u64>` words `[flag, agg_bits, incl_bits]` with
///   verified device-scoped `MemoryOrder::Release` / `MemoryOrder::Acquire` on `flag`.
#[cube(launch)]
pub fn split_scan_decoupled_kernel<P: ScanProgram>(
    arg: &mut P::Arg,
    workspace: &[Atomic<u64>],
    outer_numel: usize,
    scan_extent: usize,
    num_tiles: usize,
    #[comptime] plane_dim: u32,
    #[comptime] cube_dim_x: u32,
    #[comptime] items_per_thread: usize,
    #[comptime] item_u32_words: usize,
    #[comptime] format: StatusFormat,
) {
    let row = CUBE_POS_Y as usize;
    if row >= outer_numel || scan_extent == 0usize || num_tiles == 0usize {
        terminate!();
    }

    let tid = UNIT_POS_X;
    let plane_id = tid / comptime!(plane_dim);
    let lane = tid % comptime!(plane_dim);
    let num_planes = comptime!((cube_dim_x / plane_dim) as usize);
    let tile_size = comptime!(cube_dim_x as usize * items_per_thread);
    let smem_len = comptime!((num_planes * 2 + 1) * item_u32_words);
    let mut smem = Shared::<[u32]>::new_slice(smem_len);
    let mut tile_id_smem = Shared::<[u64]>::new_slice(2usize);
    let transpose_len = comptime!(if items_per_thread > 1 {
        (tile_size + (tile_size >> 5) + 1) * item_u32_words
    } else {
        1usize
    });
    let mut tile_smem = Shared::<[u32]>::new_slice(transpose_len);

    // Dynamic logical tile ID assignment in resident arrival order (F01).
    if tid == 0u32 {
        tile_id_smem[0usize] = workspace[row].fetch_add(1u64);
    }
    sync_cube();
    let tile_id = tile_id_smem[0usize] as usize;
    if tile_id >= num_tiles {
        terminate!();
    }

    let tile_base = tile_id * tile_size;
    let rem = scan_extent - tile_base;
    let full_tile = rem >= tile_size;
    let valid_threads = if full_tile {
        comptime!(cube_dim_x)
    } else {
        ((rem + comptime!(items_per_thread - 1)) / comptime!(items_per_thread)) as u32
    };
    let acc_valid = tid < valid_threads;

    // Stage 1: coalesced striped load + bank-conflict-free transpose + in-place local scan
    // in `tile_smem` (keeps per-element prefix in smem instead of live registers across lookback).
    let mut local_carries = Sequence::<P::Carry>::new();
    let mut single_item = P::zero_item(arg);
    let mut acc_item = P::zero_item(arg);

    if comptime!(items_per_thread > 1) {
        #[unroll]
        for e in 0..comptime!(items_per_thread) {
            let p_striped = e * comptime!(cube_dim_x as usize) + tid as usize;
            let col = tile_base + p_striped;
            let mut carry_e = P::zero_carry(arg);
            if full_tile || col < scan_extent {
                let (val, carry) = P::load_prologue(arg, row, col);
                let sbase = (p_striped + (p_striped >> 5usize)) * comptime!(item_u32_words);
                P::write_shared(arg, &mut tile_smem, sbase, val);
                carry_e = carry;
            }
            local_carries.push(carry_e);
        }
        sync_cube();
        #[unroll]
        for e in 0..comptime!(items_per_thread) {
            let p_blocked = (tid as usize) * comptime!(items_per_thread) + e;
            let col = tile_base + p_blocked;
            if full_tile || col < scan_extent {
                let sbase = (p_blocked + (p_blocked >> 5usize)) * comptime!(item_u32_words);
                let val = P::read_shared(arg, &mut tile_smem, sbase);
                if comptime!(e == 0) {
                    acc_item = val;
                } else {
                    acc_item = P::combine(arg, acc_item.clone(), val);
                }
                P::write_shared(arg, &mut tile_smem, sbase, acc_item.clone());
            }
        }
    } else {
        let col = tile_base + tid as usize;
        let mut carry_e = P::zero_carry(arg);
        if full_tile || col < scan_extent {
            let (val, carry) = P::load_prologue(arg, row, col);
            acc_item = val;
            single_item = acc_item.clone();
            carry_e = carry;
        }
        local_carries.push(carry_e);
    }

    // Stage 2: intra-plane inclusive scan & preceding-thread exclusive prefix.
    let (plane_incl, thread_excl) =
        plane_scan_contiguous::<P>(arg, acc_valid, acc_item, lane, plane_dim);

    // Stage 3 + Decoupled Lookback (fused into a single Barrier 2!):
    // Publish per-plane totals -> Barrier 1 -> plane 0 scans plane totals AND runs
    // warp-parallel 32-wide decoupled lookback -> Barrier 2 broadcasts both
    // `plane_excl` and `tile_id_smem[1]` (exclusive tile carry) to all threads.
    let slot_words = comptime!(item_u32_words);
    let excl_offset = comptime!(num_planes * item_u32_words);
    let valid_planes = (valid_threads + comptime!(plane_dim - 1)) / comptime!(plane_dim);

    if comptime!(num_planes > 1) {
        let plane_start = plane_id * comptime!(plane_dim);
        if valid_threads > plane_start {
            let rem_in_plane = valid_threads - plane_start;
            let last_lane = if rem_in_plane >= comptime!(plane_dim) {
                comptime!(plane_dim - 1)
            } else {
                rem_in_plane - 1u32
            };
            if lane == last_lane {
                let base = (plane_id as usize) * slot_words;
                P::write_shared(arg, &mut smem, base, plane_incl.clone());
            }
        }
        // Barrier 1: publish per-plane totals to plane 0.
        sync_cube();
    }

    let words_per_tile = comptime!(match format {
        StatusFormat::Packed32 => 1usize,
        StatusFormat::Split64 => 3usize,
    });
    let status_base = outer_numel + row * num_tiles * words_per_tile;

    if plane_id == 0u32 {
        // Compute plane exclusive prefixes and broadcast `tile_total` within plane 0.
        let mut agg_bits = 0u64;
        let total_src_lane = if comptime!(num_planes > 1) {
            valid_planes - 1u32
        } else {
            valid_threads - 1u32
        };
        if comptime!(num_planes > 1) {
            let has_plane = lane < valid_planes;
            let mut p_item = P::zero_item(arg);
            if has_plane {
                let base = (lane as usize) * slot_words;
                p_item = P::read_shared(arg, &mut smem, base);
            }
            let plane0_steps = comptime!((num_planes.next_power_of_two() as u32).ilog2());
            let (pincl_i, pexcl_i) =
                plane_scan_contiguous_steps::<P>(arg, has_plane, p_item, lane, plane0_steps);
            if has_plane {
                let ebase = excl_offset + (lane as usize) * slot_words;
                P::write_shared(arg, &mut smem, ebase, pexcl_i);
            }
            if lane == total_src_lane {
                agg_bits = P::pack_u64(arg, pincl_i);
            }
        } else if lane == total_src_lane {
            agg_bits = P::pack_u64(arg, plane_incl);
        }
        if lane == total_src_lane {
            tile_id_smem[1usize] = agg_bits;
        }
        sync_plane();
        let my_slot = status_base + tile_id * words_per_tile;

        if tile_id == 0usize {
            // Tile 0 publishes its inclusive prefix directly.
            if lane == comptime!(plane_dim - 1) {
                let tile_total_bits = tile_id_smem[1usize];
                match comptime!(format) {
                    StatusFormat::Packed32 => {
                        let word = ((tile_total_bits & 0xFFFF_FFFFu64) << 32u64) | 2u64;
                        workspace[my_slot].store_ordered(
                            word,
                            comptime!(MemoryOrder::Release),
                            comptime!(SyncScope::Device),
                        );
                    }
                    StatusFormat::Split64 => {
                        workspace[my_slot + 2usize].store(tile_total_bits);
                        workspace[my_slot].store_ordered(
                            2u64,
                            comptime!(MemoryOrder::Release),
                            comptime!(SyncScope::Device),
                        );
                    }
                }
                tile_id_smem[1usize] = 0u64;
            }
        } else {
            // Publish this tile's AGGREGATE first so subsequent tiles never stall on us.
            if lane == comptime!(plane_dim - 1) {
                let tile_total_bits = tile_id_smem[1usize];
                match comptime!(format) {
                    StatusFormat::Packed32 => {
                        let word = ((tile_total_bits & 0xFFFF_FFFFu64) << 32u64) | 1u64;
                        workspace[my_slot].store_ordered(
                            word,
                            comptime!(MemoryOrder::Release),
                            comptime!(SyncScope::Device),
                        );
                    }
                    StatusFormat::Split64 => {
                        workspace[my_slot + 1usize].store(tile_total_bits);
                        workspace[my_slot].store_ordered(
                            1u64,
                            comptime!(MemoryOrder::Release),
                            comptime!(SyncScope::Device),
                        );
                    }
                }
            }

            // Warp-parallel decoupled lookback: inspect `plane_dim` predecessors in parallel
            // per iteration (Merrill & Garland 2016) with verified device acquire semantics (F02).
            let mut window_end = tile_id;
            let mut excl_valid = false;
            let mut excl_item = P::zero_item(arg);
            let mut done = false;
            while !done {
                let first_active_lane = if window_end >= comptime!(plane_dim as usize) {
                    0u32
                } else {
                    comptime!(plane_dim) - (window_end as u32)
                };
                let active = lane >= first_active_lane;
                let mut flag = 0u32;
                let mut payload_bits = 0u64;
                // Converged plane-wide polling (mirrors CUB WaitForValid):
                // Every lane in plane 0 stays converged across polling iterations via
                // `sync_plane()` + `plane_any(...)`, eliminating per-lane divergent spin
                // loops while strictly preserving Packed32 / Split64 Acquire ordering.
                let mut any_waiting = true;
                while any_waiting {
                    if active && flag == 0u32 {
                        let pred = window_end + (lane as usize) - comptime!(plane_dim as usize);
                        let pred_slot = status_base + pred * words_per_tile;
                        match comptime!(format) {
                            StatusFormat::Packed32 => {
                                let word = workspace[pred_slot].load_ordered(
                                    comptime!(MemoryOrder::Acquire),
                                    comptime!(SyncScope::Device),
                                );
                                flag = (word & 0xFFFF_FFFFu64) as u32;
                                payload_bits = word >> 32u64;
                            }
                            StatusFormat::Split64 => {
                                flag = workspace[pred_slot].load_ordered(
                                    comptime!(MemoryOrder::Acquire),
                                    comptime!(SyncScope::Device),
                                ) as u32;
                                if flag == 1u32 {
                                    payload_bits = workspace[pred_slot + 1usize].load();
                                } else if flag == 2u32 {
                                    payload_bits = workspace[pred_slot + 2usize].load();
                                }
                            }
                        }
                    }
                    sync_plane();
                    any_waiting = plane_any(active && flag == 0u32);
                }

                let tag = if active && flag == 2u32 {
                    lane + 1u32
                } else {
                    0u32
                };
                let max_tag = plane_max(tag);
                let found = max_tag > 0u32;
                let start_lane = if found {
                    max_tag - 1u32
                } else {
                    first_active_lane
                };

                // Strictly left-to-right inclusive combine across contiguous suffix `[start_lane .. plane_dim)`.
                let mut win_item = P::unpack_u64(arg, payload_bits);
                let mut delta = 1u32;
                while delta < comptime!(plane_dim) {
                    let peer = P::shuffle_up(arg, win_item.clone(), delta);
                    if lane >= start_lane + delta {
                        win_item = P::combine(arg, peer, win_item.clone());
                    }
                    delta *= 2u32;
                }

                if lane == comptime!(plane_dim - 1) {
                    // Older `win_item` on LEFT, newer `excl_item` on RIGHT.
                    if excl_valid {
                        excl_item = P::combine(arg, win_item.clone(), excl_item.clone());
                    } else {
                        excl_item = win_item.clone();
                        excl_valid = true;
                    }
                }

                if found {
                    done = true;
                } else {
                    window_end -= comptime!(plane_dim as usize);
                }
            }

            if lane == comptime!(plane_dim - 1) {
                let tile_total_item = P::unpack_u64(arg, tile_id_smem[1usize]);
                let incl_item = P::combine(arg, excl_item.clone(), tile_total_item);
                let incl_bits = P::pack_u64(arg, incl_item);
                match comptime!(format) {
                    StatusFormat::Packed32 => {
                        let word = ((incl_bits & 0xFFFF_FFFFu64) << 32u64) | 2u64;
                        workspace[my_slot].store_ordered(
                            word,
                            comptime!(MemoryOrder::Release),
                            comptime!(SyncScope::Device),
                        );
                    }
                    StatusFormat::Split64 => {
                        workspace[my_slot + 2usize].store(incl_bits);
                        workspace[my_slot].store_ordered(
                            2u64,
                            comptime!(MemoryOrder::Release),
                            comptime!(SyncScope::Device),
                        );
                    }
                }
                tile_id_smem[1usize] = P::pack_u64(arg, excl_item);
            }
        }
    }

    // Fused Barrier 2: publish BOTH `plane_excl` and `tile_id_smem[1]` to all threads.
    sync_cube();

    let mut plane_excl = P::zero_item(arg);
    if comptime!(num_planes > 1) && plane_id > 0u32 && plane_id < valid_planes {
        let my_ebase = excl_offset + (plane_id as usize) * slot_words;
        plane_excl = P::read_shared(arg, &mut smem, my_ebase);
    }

    let carry_valid = tile_id > 0usize;
    let mut carry_item = P::zero_item(arg);
    if carry_valid {
        carry_item = P::unpack_u64(arg, tile_id_smem[1usize]);
    }

    // Stage 4: exact four-level ordered composition + coalesced striped epilogue/store.
    let (fp_v, fp_i) = compose_three_level_prefix::<P>(
        arg,
        carry_valid,
        carry_item,
        acc_valid && plane_id > 0u32,
        plane_excl,
        acc_valid && lane > 0u32,
        thread_excl,
    );

    if comptime!(items_per_thread > 1) {
        #[unroll]
        for e in 0..comptime!(items_per_thread) {
            let p_blocked = (tid as usize) * comptime!(items_per_thread) + e;
            let col = tile_base + p_blocked;
            if full_tile || col < scan_extent {
                let sbase = (p_blocked + (p_blocked >> 5usize)) * comptime!(item_u32_words);
                if fp_v {
                    let local_e = P::read_shared(arg, &mut tile_smem, sbase);
                    let final_e = P::combine(arg, fp_i.clone(), local_e);
                    P::write_shared(arg, &mut tile_smem, sbase, final_e);
                }
            }
        }
        sync_cube();
        #[unroll]
        for e in 0..comptime!(items_per_thread) {
            let p_striped = e * comptime!(cube_dim_x as usize) + tid as usize;
            let col = tile_base + p_striped;
            if full_tile || col < scan_extent {
                let sbase = (p_striped + (p_striped >> 5usize)) * comptime!(item_u32_words);
                let final_e = P::read_shared(arg, &mut tile_smem, sbase);
                let carry_e = local_carries.index(e).clone();
                P::store_epilogue(arg, row, col, final_e, carry_e);
            }
        }
    } else {
        let col = tile_base + tid as usize;
        if full_tile || col < scan_extent {
            let carry_e = local_carries.index(0usize).clone();
            let mut final_e = single_item.clone();
            if fp_v {
                final_e = P::combine(arg, fp_i.clone(), single_item);
            }
            P::store_epilogue(arg, row, col, final_e, carry_e);
        }
    }
}

/// Multi-pass fallback Pass 1: reduce each tile's aggregate into `partials[row * num_tiles + tile_id]`.
#[cube(launch)]
pub fn multi_pass_reduce_kernel<P: ScanProgram>(
    arg: &mut P::Arg,
    partials: &mut [u64],
    outer_numel: usize,
    scan_extent: usize,
    num_tiles: usize,
    #[comptime] plane_dim: u32,
    #[comptime] cube_dim_x: u32,
    #[comptime] items_per_thread: usize,
    #[comptime] item_u32_words: usize,
) {
    let tile_id = CUBE_POS_X as usize;
    let row = CUBE_POS_Y as usize;
    if row >= outer_numel || tile_id >= num_tiles {
        terminate!();
    }

    let tid = UNIT_POS_X;
    let plane_id = tid / comptime!(plane_dim);
    let lane = tid % comptime!(plane_dim);
    let num_planes = comptime!((cube_dim_x / plane_dim) as usize);
    let tile_size = comptime!(cube_dim_x as usize * items_per_thread);
    let tile_base = tile_id * tile_size;
    let rem = scan_extent - tile_base;
    let full_tile = rem >= tile_size;
    let valid_threads = if full_tile {
        comptime!(cube_dim_x)
    } else {
        ((rem + comptime!(items_per_thread - 1)) / comptime!(items_per_thread)) as u32
    };
    let acc_valid = tid < valid_threads;

    let smem_len = comptime!((num_planes * 2 + 1) * item_u32_words);
    let mut smem = Shared::<[u32]>::new_slice(smem_len);

    let mut acc_item = P::zero_item(arg);
    #[unroll]
    for e in 0..comptime!(items_per_thread) {
        let col = tile_base + (tid as usize) * comptime!(items_per_thread) + e;
        if full_tile || col < scan_extent {
            let (val, _) = P::load_prologue(arg, row, col);
            if comptime!(e == 0) {
                acc_item = val;
            } else {
                acc_item = P::combine(arg, acc_item.clone(), val);
            }
        }
    }

    let (plane_incl, _) = plane_scan_contiguous::<P>(arg, acc_valid, acc_item, lane, plane_dim);
    let (_, tile_total) = cross_plane_prefix::<P>(
        arg,
        plane_incl,
        plane_id,
        lane,
        valid_threads,
        &mut smem,
        plane_dim,
        num_planes,
        item_u32_words,
        false,
        true,
    );

    if tid == 0u32 {
        partials[row * num_tiles + tile_id] = P::pack_u64(arg, tile_total);
    }
}

/// Multi-pass fallback Pass 2: single-cube inclusive scan over `partials` in place.
#[cube(launch)]
pub fn multi_pass_scan_partials_kernel<P: ScanProgram>(
    arg: &mut P::Arg,
    partials: &mut [u64],
    outer_numel: usize,
    num_tiles: usize,
    #[comptime] plane_dim: u32,
    #[comptime] cube_dim_x: u32,
    #[comptime] item_u32_words: usize,
) {
    let row = CUBE_POS_X as usize;
    if row >= outer_numel || num_tiles == 0usize {
        terminate!();
    }

    let tid = UNIT_POS_X;
    let plane_id = tid / comptime!(plane_dim);
    let lane = tid % comptime!(plane_dim);
    let num_planes = comptime!((cube_dim_x / plane_dim) as usize);
    let tile_size = comptime!(cube_dim_x as usize);
    let smem_len = comptime!((num_planes * 2 + 1) * item_u32_words);
    let mut smem = Shared::<[u32]>::new_slice(smem_len);

    let mut carry_valid = false;
    let mut carry_item = P::zero_item(arg);
    let mut base = 0usize;
    while base < num_tiles {
        let rem = num_tiles - base;
        let has_next_tile = rem > tile_size;
        let valid_threads = if rem >= tile_size {
            comptime!(cube_dim_x)
        } else {
            rem as u32
        };
        let idx = base + tid as usize;
        let valid = tid < valid_threads;
        let mut item = P::zero_item(arg);
        if valid {
            item = P::unpack_u64(arg, partials[row * num_tiles + idx]);
        }
        let (plane_incl, thread_excl) =
            plane_scan_contiguous::<P>(arg, valid, item.clone(), lane, plane_dim);
        let (plane_excl, tile_total) = cross_plane_prefix::<P>(
            arg,
            plane_incl,
            plane_id,
            lane,
            valid_threads,
            &mut smem,
            plane_dim,
            num_planes,
            item_u32_words,
            has_next_tile,
            has_next_tile,
        );
        if valid {
            let (fp_v, fp_i) = compose_three_level_prefix::<P>(
                arg,
                carry_valid,
                carry_item.clone(),
                plane_id > 0u32,
                plane_excl,
                lane > 0u32,
                thread_excl,
            );
            let mut final_i = item.clone();
            if fp_v {
                final_i = P::combine(arg, fp_i.clone(), item);
            }
            partials[row * num_tiles + idx] = P::pack_u64(arg, final_i);
        }
        if has_next_tile {
            if carry_valid {
                carry_item = P::combine(arg, carry_item.clone(), tile_total.clone());
            } else {
                carry_item = tile_total.clone();
                carry_valid = true;
            }
        }
        base += tile_size;
    }
}

/// Multi-pass fallback Pass 3: add scanned predecessor block prefix to each tile and run epilogue.
#[cube(launch)]
pub fn multi_pass_apply_kernel<P: ScanProgram>(
    arg: &mut P::Arg,
    partials: &[u64],
    outer_numel: usize,
    scan_extent: usize,
    num_tiles: usize,
    #[comptime] plane_dim: u32,
    #[comptime] cube_dim_x: u32,
    #[comptime] items_per_thread: usize,
    #[comptime] item_u32_words: usize,
) {
    let tile_id = CUBE_POS_X as usize;
    let row = CUBE_POS_Y as usize;
    if row >= outer_numel || tile_id >= num_tiles {
        terminate!();
    }

    let tid = UNIT_POS_X;
    let plane_id = tid / comptime!(plane_dim);
    let lane = tid % comptime!(plane_dim);
    let num_planes = comptime!((cube_dim_x / plane_dim) as usize);
    let tile_size = comptime!(cube_dim_x as usize * items_per_thread);
    let tile_base = tile_id * tile_size;
    let rem = scan_extent - tile_base;
    let full_tile = rem >= tile_size;
    let valid_threads = if full_tile {
        comptime!(cube_dim_x)
    } else {
        ((rem + comptime!(items_per_thread - 1)) / comptime!(items_per_thread)) as u32
    };
    let acc_valid = tid < valid_threads;

    let smem_len = comptime!((num_planes * 2 + 1) * item_u32_words);
    let mut smem = Shared::<[u32]>::new_slice(smem_len);

    let mut local_items = Sequence::<P::Item>::new();
    let mut local_carries = Sequence::<P::Carry>::new();
    let mut acc_item = P::zero_item(arg);
    #[unroll]
    for e in 0..comptime!(items_per_thread) {
        let col = tile_base + (tid as usize) * comptime!(items_per_thread) + e;
        let mut item_e = P::zero_item(arg);
        let mut carry_e = P::zero_carry(arg);
        if full_tile || col < scan_extent {
            let (val, carry) = P::load_prologue(arg, row, col);
            if comptime!(e == 0) {
                acc_item = val;
            } else {
                acc_item = P::combine(arg, acc_item.clone(), val);
            }
            item_e = acc_item.clone();
            carry_e = carry;
        }
        local_items.push(item_e);
        local_carries.push(carry_e);
    }

    let (plane_incl, thread_excl) =
        plane_scan_contiguous::<P>(arg, acc_valid, acc_item, lane, plane_dim);
    let (plane_excl, _) = cross_plane_prefix::<P>(
        arg,
        plane_incl,
        plane_id,
        lane,
        valid_threads,
        &mut smem,
        plane_dim,
        num_planes,
        item_u32_words,
        false,
        false,
    );

    let carry_valid = tile_id > 0usize;
    let mut carry_item = P::zero_item(arg);
    if carry_valid {
        carry_item = P::unpack_u64(arg, partials[row * num_tiles + tile_id - 1usize]);
    }

    let (fp_v, fp_i) = compose_three_level_prefix::<P>(
        arg,
        carry_valid,
        carry_item,
        acc_valid && plane_id > 0u32,
        plane_excl,
        acc_valid && lane > 0u32,
        thread_excl,
    );

    #[unroll]
    for e in 0..comptime!(items_per_thread) {
        let col = tile_base + (tid as usize) * comptime!(items_per_thread) + e;
        if full_tile || col < scan_extent {
            let local_e = local_items.index(e).clone();
            let carry_e = local_carries.index(e).clone();
            let mut final_e = local_e.clone();
            if fp_v {
                final_e = P::combine(arg, fp_i.clone(), local_e);
            }
            P::store_epilogue(arg, row, col, final_e, carry_e);
        }
    }
}
