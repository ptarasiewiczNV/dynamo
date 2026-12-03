// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::{Context as _, Result, bail, ensure};
use bytes::Bytes;
use rmp::Marker::*;
use rmp::decode::{RmpRead, read_array_len, read_map_len, read_marker};

/// Advance past one map without allocating a value tree or copying image buffers.
/// A container contributes child markers; scalar payloads can be skipped in one step.
fn take_map(input: &mut &[u8]) -> Result<()> {
    let mut remaining = u64::from(read_map_len(input)?) * 2;
    while remaining > 0 {
        remaining -= 1;
        let marker = read_marker(input).map_err(|error| error.0)?;
        let bytes = match marker {
            Null | True | False | FixPos(_) | FixNeg(_) => 0,
            U8 | I8 => 1,
            U16 | I16 | FixExt1 => 2,
            FixExt2 => 3,
            U32 | I32 | F32 => 4,
            FixExt4 => 5,
            U64 | I64 | F64 => 8,
            FixExt8 => 9,
            FixExt16 => 17,
            FixStr(n) => u64::from(n),
            Bin8 | Str8 | Ext8 => u64::from(input.read_data_u8()?) + u64::from(marker == Ext8),
            Bin16 | Str16 | Ext16 => u64::from(input.read_data_u16()?) + u64::from(marker == Ext16),
            Bin32 | Str32 | Ext32 => u64::from(input.read_data_u32()?) + u64::from(marker == Ext32),
            FixArray(_) | Array16 | Array32 | FixMap(_) | Map16 | Map32 => {
                remaining += match marker {
                    FixArray(n) => u64::from(n),
                    Array16 => u64::from(input.read_data_u16()?),
                    Array32 => u64::from(input.read_data_u32()?),
                    _ => 2 * u64::from(rmp::decode::marker_to_len(input, marker)?),
                };
                0
            }
            Reserved => bail!("reserved MessagePack marker"),
        };
        *input = input
            .get(usize::try_from(bytes)?..)
            .context("truncated MessagePack value")?;
    }
    Ok(())
}

pub(super) fn is_single_map(mut input: &[u8]) -> bool {
    take_map(&mut input).is_ok() && input.is_empty()
}

pub(super) fn split_results(data: Bytes, expected: usize) -> Result<Vec<Bytes>> {
    let mut input = data.as_ref();
    ensure!(
        read_array_len(&mut input)? as usize == expected,
        "wrong OpenPI result count"
    );
    let mut results = Vec::with_capacity(expected);
    for _ in 0..expected {
        let start = data.len() - input.len();
        take_map(&mut input)?;
        results.push(data.slice(start..data.len() - input.len()));
    }
    ensure!(input.is_empty(), "trailing bytes in OpenPI batch result");
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fanout_preserves_raw_maps_and_rejects_partial_or_extra_results() {
        // A map16 with a binary key and an array16 containing an ext8 and a bin32.
        let map = &[
            0xde, 0, 1, 0xc4, 1, 0xff, 0xdc, 0, 2, 0xc7, 1, 42, 0xff, 0xc6, 0, 0, 0, 2, 0x80, 0xc1,
        ][..];
        let other = &[0x81, 0xa1, b'x', 0x93, 1, 0xc0, 0x80][..];
        let frame = Bytes::from([&[0x92][..], map, other].concat());
        assert_eq!(split_results(frame.clone(), 2).unwrap(), [map, other]);
        assert!(split_results(frame.clone(), 1).is_err());
        for end in 0..frame.len() {
            assert!(split_results(frame.slice(..end), 2).is_err());
        }
        assert!(split_results([&frame[..], &[0x80]].concat().into(), 2).is_err());
        assert!(!is_single_map(&[0x81, 0, 0xc1]));
    }
}
