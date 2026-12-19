// SPDX-License-Identifier: Apache-2.0
//! Where each value a forward computes lies, decided at expansion: the body's dataflow
//! ([`FlowValue`]), each value's width, and what the target's op does with its result ([`Lands`])
//! give every value an arena slot, reused once every value in it is dead. A slot's bytes scale with
//! the step's rows, so a target holds each slot's width per row and each call's slot, and its
//! forward computes every offset as a constant of its rows.
//!
//! A value is live from its op to its last read; a value an op's result keeps (a view of it, a sum
//! onto it, an operand the result may be written over) lives as long as that result, and the
//! operand a lazy op reads lives until the op runs. A value a loop carries is held over the whole
//! loop ([`FlowValue::at`] says so).

use crate::forward_parts::{FlowValue, Landing, Shaped};

/// Where a target's op leaves its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lands {
    /// In bytes of its own.
    Fresh,
    /// In bytes of its own, its operands computed in its own kernel: never stored.
    Fuses,
    /// In bytes of its own, computed when its first reader needs it: operand `i` read then.
    Lazy(usize),
    /// In bytes of its own or over operand `i`'s (as its kernel chooses): operand `i` kept as long
    /// as the result.
    Keeps(usize),
    /// In operand `i`'s bytes: the same value, regrouped or wrapped.
    View(usize),
    /// Each result `e` in operand `e`'s bytes.
    Views,
    /// A sum of operand `onto`'s residual and operand `delta`, each where it lies, added by the
    /// op that reads the sum.
    Sum { delta: usize, onto: usize },
}

/// Each value's slot and each slot's width.
#[derive(Debug, Default)]
pub struct Placed {
    /// Each slot's elements per row: the widest value it holds.
    pub slots: Vec<u64>,
    /// Each call's result's slot, where its result is stored in bytes of its own (by call).
    pub calls: Vec<Option<usize>>,
    /// The call whose result is the forward's final hidden states ([`Landing::Hidden`]), and their
    /// elements per row: they land where the step lands them, in no slot.
    pub hidden: Option<(u32, u64)>,
}

/// Place `flow`'s values: `width` is a value's elements per row by where its shape is keyed
/// (`None`, a value that is no activation), and `lands` the target's op's result.
pub fn place(
    flow: &[FlowValue],
    width: impl Fn(Shaped) -> Option<u64>,
    lands: impl Fn(&str) -> Lands,
) -> Placed {
    // The structural merge of an `if`'s arms keeps both.
    let lands = |op: &str| match op {
        "merge" => None,
        _ => Some(lands(op)),
    };
    // Which of its call's results each value is: a call's results are in order.
    let elem: Vec<usize> = (0..flow.len())
        .map(|v| (0..v).rev().take_while(|&u| flow[u].call == flow[v].call).count())
        .collect();
    // Each value's readers: the reading value, and the operand it reads it as.
    let mut readers: Vec<Vec<(usize, usize)>> = vec![Vec::new(); flow.len()];
    for (u, value) in flow.iter().enumerate() {
        for (i, v) in value.operands.iter().enumerate() {
            // A result of several reads only its own operand: its siblings read the others.
            let sibling = lands(value.op) == Some(Lands::Views) && i != elem[u];
            if let Some(v) = *v
                && !sibling
            {
                readers[v].push((u, i));
            }
        }
    }
    // Whether `u` reads operand `i` as bytes it keeps or computes later: when `u` is needed.
    let through = |u: usize, i: usize| match lands(flow[u].op) {
        None => true,
        Some(Lands::Fresh | Lands::Fuses) => false,
        Some(Lands::Lazy(j) | Lands::Keeps(j) | Lands::View(j)) => i == j,
        Some(Lands::Views) => i == elem[u],
        Some(Lands::Sum { onto, .. }) => i == onto,
    };
    // The value a sum's residual lies in: the first value of the chain of sums onto it.
    let root = |mut v: usize| {
        while let Some(Lands::Sum { onto, .. }) = lands(flow[v].op)
            && let Some(Some(o)) = flow[v].operands.get(onto)
        {
            v = *o;
        }
        v
    };
    let mut span: Vec<(u32, u32)> = flow.iter().map(|v| (v.at, v.last)).collect();
    // When each value is first needed (a reader that runs reads it at its call), and how long the bytes it was given are (a sum's addend,
    // which the norm reading the sum may write its result over).
    let (mut due, mut held) = (vec![0u32; flow.len()], vec![0u32; flow.len()]);
    // Whether each value is stored: not when every reader computes it in its own kernel.
    let mut stored = vec![true; flow.len()];
    // Users before the values they read, so each value's span is whole when it is reached.
    for v in (0..flow.len()).rev() {
        let rs = &readers[v];
        due[v] = (rs.iter())
            .map(|&(u, i)| if through(u, i) { due[u] } else { flow[u].call })
            .min()
            .unwrap_or(span[v].1);
        held[v] = (rs.iter())
            .map(|&(u, i)| match lands(flow[u].op) {
                Some(Lands::Keeps(j)) if i == j => span[u].1,
                Some(Lands::View(j)) if i == j => held[u],
                Some(Lands::Views) if i == elem[u] => held[u],
                _ => 0,
            })
            .fold(due[v], u32::max);
        stored[v] = rs.is_empty()
            || rs.iter().any(|&(u, i)| match lands(flow[u].op) {
                Some(Lands::Fuses) => false,
                Some(Lands::View(j)) if i == j => stored[u],
                Some(Lands::Views) if i == elem[u] => stored[u],
                _ => true,
            });
        let operand = |i: usize| flow[v].operands.get(i).copied().flatten();
        let whole = span[v];
        let mut keep = |k: Option<usize>, (start, end): (u32, u32)| {
            if let Some(k) = k {
                span[k] = (span[k].0.min(start), span[k].1.max(end));
            }
        };
        match lands(flow[v].op) {
            None => (flow[v].operands.iter()).for_each(|&k| keep(k, whole)),
            Some(Lands::Fresh | Lands::Fuses) => {}
            Some(Lands::Lazy(i)) => keep(operand(i), (u32::MAX, due[v])),
            Some(Lands::Keeps(i) | Lands::View(i)) => keep(operand(i), whole),
            Some(Lands::Views) => keep(operand(elem[v]), whole),
            Some(Lands::Sum { delta, onto }) => {
                keep(operand(delta), (whole.0, held[v]));
                keep(operand(onto).map(root), whole);
            }
        }
    }
    // The values stored in bytes of their own, by when they are computed.
    let mut own: Vec<(usize, u64)> = (flow.iter().enumerate())
        .filter(|&(i, v)| v.lands == Landing::Placed && stored[i])
        .filter(|(_, v)| {
            matches!(
                lands(v.op),
                Some(Lands::Fresh | Lands::Fuses | Lands::Lazy(_) | Lands::Keeps(_))
            )
        })
        .filter_map(|(i, v)| Some((i, width(v.shape)?)))
        .collect();
    own.sort_by_key(|&(i, _)| (span[i].0, i));
    // Each slot: its width, and the last time a value in it is read.
    let mut slots: Vec<(u64, u32)> = Vec::new();
    let calls = flow.iter().map(|v| v.call).max().map_or(0, |c| c as usize + 1);
    let mut placed = Placed {
        slots: Vec::new(),
        calls: vec![None; calls],
        hidden: None,
    };
    for (v, w) in own {
        let (start, end) = span[v];
        let free = |s: &(usize, &(u64, u32))| s.1.1 < start;
        let slot = (slots.iter().enumerate())
            .filter(free)
            .filter(|(_, s)| s.0 >= w)
            .min_by_key(|(_, s)| s.0)
            .or_else(|| (slots.iter().enumerate()).filter(free).max_by_key(|(_, s)| s.0))
            .map(|(i, _)| i);
        let slot = match slot {
            Some(i) => i,
            None => {
                slots.push((0, 0));
                slots.len() - 1
            }
        };
        slots[slot] = (slots[slot].0.max(w), end);
        placed.calls[flow[v].call as usize] = Some(slot);
    }
    placed.slots = slots.into_iter().map(|(w, _)| w).collect();
    placed.hidden = (flow.iter())
        .find(|v| v.lands == Landing::Hidden)
        .and_then(|v| Some((v.call, width(v.shape)?)));
    placed
}
