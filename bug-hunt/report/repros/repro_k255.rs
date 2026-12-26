//! K255 (run 2026-12-25-fixcheck-2): #131 changed the dtype / shape that a filter after a
//! ByteShuffle or BitShuffle works on, with no archive format change, so archives written by jix
//! 0.1.0 / 0.1.1 with a multi-filter chain read back wrong values (with Ok), and an 8-dim one fails
//! to load.
//!
//! The fixtures below were written by jix 0.1.1 (git 871fee0, whose codec and archive code is
//! identical to 0.1.0 / d6005d4) from a scratch build; 0.1.1 reads each of them back correctly.
//! Each test asserts the correct behavior (the written values), so it fails while the bug exists.
//!
//! cargo test --manifest-path jix/Cargo.toml --all-features --test repro_k255 -- --nocapture

use std::io::Cursor;

use jix::Array;
use jix::storage::ArchiveValidation;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn expected_f32() -> Vec<f32> {
    (0..16).map(|i| i as f32 * 1.5 - 4.0).collect()
}

fn read_f32(hex: &str) -> Vec<f32> {
    let a = Array::read_from(Cursor::new(unhex(hex)), None, ArchiveValidation::Strict)
        .expect("a 0.1.1 archive must load");
    let a = a.into_typed::<f32>().unwrap();
    a.to_ndarray::<ndarray::Ix1>().unwrap().to_vec()
}

// Written by 0.1.1: f32, shape [16], filters [ByteShuffle] (the default) - control, passes.
const V011_F32_BS: &str = "6a697831080802120410011801060a01101201101a0a0a0a04080a1001200428041010181022020a002a020a003a004f000000000000000c000000000000005b00000000000000320000000000000000000000000000003200000028b52ffd20404d010024020000802080000060a0d00018304860788894c0c0bf3f404040404141414141414141010022c002";
// Written by 0.1.1: f32, shape [16], filters [ByteShuffle, BitShuffle].
const V011_F32_BS_BIT: &str = "6a697831080802120410011801060a01101201101e0a0a0a04080a1001200428041010181022020a002a020a002a0212003a0053000000000000000c000000000000005f000000000000003e0000000000000000000000000000003e00000028b52ffd2040ad0100840200c0000800f800110c000c000b00fa001000d00010001000180014001600e0001b1a001000e6000a0400310304ee98991f01dc";
// Written by 0.1.1: f32, shape [16], filters [ByteShuffle, ByteShuffle].
const V011_F32_BS_BS: &str = "6a697831080802120410011801060a01101201101e0a0a0a04080a1001200428041010181022020a002a020a002a020a003a0053000000000000000c000000000000005f00000000000000310000000000000000000000000000003100000028b52ffd2040450100e0000080000060c0404141002060187880a03088bf00d048943f4041410400c0d0333901f90c000b";
// Written by 0.1.1: f32, shape [16], filters [BitShuffle, ByteShuffle].
const V011_F32_BIT_BS: &str = "6a697831080802120410011801060a01101201101e0a0a0a04080a1001200428041010181022020a002a0212002a020a003a0053000000000000000c000000000000005f00000000000000320000000000000000000000000000003200000028b52ffd20404d0100f8000080a00c0c0cf30080a638ff0000ff0062c50c0c0c07006a34c000000000041000c4144e0c8105";
// Written by 0.1.1: u16, shape [2; 8], filters [ByteShuffle, BitShuffle].
const V011_U16_8D_BS_BIT: &str = "6a697831080802120410011801140a08020202020202020212080202020202020202200a0a0a04080610012002280210800218800222020a002a020a002a0212003a0063000000000000000c000000000000006f000000000000006a0000000000000000000000000000006a00000028b52ffd600001050300980000ff00ff00fff000cc00aa00ff00000000003120b0c3b41ac0a146604b00820408104080008104081020804006020910c88000010270c008813d01e9668ca774a7639d6c7774661684330c20809be12c2060068c0852027a00e9321b6a1b";

#[test]
fn v011_byte_shuffle_control() {
    assert_eq!(read_f32(V011_F32_BS), expected_f32());
}

#[test]
fn v011_byte_shuffle_bit_shuffle() {
    let got = read_f32(V011_F32_BS_BIT);
    println!("[ByteShuffle, BitShuffle] got {got:?}");
    assert_eq!(got, expected_f32());
}

#[test]
fn v011_byte_shuffle_byte_shuffle() {
    let got = read_f32(V011_F32_BS_BS);
    println!("[ByteShuffle, ByteShuffle] got {got:?}");
    assert_eq!(got, expected_f32());
}

#[test]
fn v011_bit_shuffle_byte_shuffle() {
    let got = read_f32(V011_F32_BIT_BS);
    println!("[BitShuffle, ByteShuffle] got {got:?}");
    assert_eq!(got, expected_f32());
}

#[test]
fn v011_8d_byte_shuffle_bit_shuffle() {
    let a = Array::read_from(
        Cursor::new(unhex(V011_U16_8D_BS_BIT)),
        None,
        ArchiveValidation::Strict,
    );
    let a = match a {
        Ok(a) => a,
        Err(e) => panic!("a 0.1.1 archive of an 8-dim array must load, got Err: {e}"),
    };
    let got = a.into_typed::<u16>().unwrap().to_ndarray::<ndarray::IxDyn>().unwrap();
    let expected = ndarray::ArrayD::from_shape_fn(ndarray::IxDyn(&[2; 8]), |ix| {
        ndarray::Dimension::as_array_view(&ix).iter().enumerate().map(|(i, &v)| v << i).sum::<usize>() as u16
    });
    assert_eq!(got, expected);
}
