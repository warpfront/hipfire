// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Certified gfx1100 PeaceMaker twin objects (Inkling-2 mix family and hi/lo down/blend), embedded as
//! pinned, receipt-carrying blobs. Each `sha256` is the pin `Gpu::railgun_register_pinned_object` checks.

/// The only architecture these objects are certified for.
pub const ARCH: &str = "gfx1100";

/// One embedded object with its pin and `railgun-cert` receipt.
pub struct PinnedObject {
    pub module: &'static str,
    pub symbol: &'static str,
    /// Lowercase SHA-256 of `image` (the pin).
    pub sha256: &'static str,
    pub image: &'static [u8],
    pub receipt: &'static [u8],
}

pub struct PinnedMixObject {
    /// `"f32"` or `"q8"`.
    pub mode: &'static str,
    pub code: &'static str,
    pub object: PinnedObject,
}

macro_rules! object {
    ($m:literal, $code:literal, $sha:literal) => {
        PinnedMixObject {
            mode: $m,
            code: $code,
            object: PinnedObject {
                module: concat!("inkling2_mix_pm_", $m, "_", $code, "_gfx1100"),
                symbol: concat!("inkling2_fz_mix_norm_rot_", $m, "_pm_", $code, "_gfx1100"),
                sha256: $sha,
                image: include_bytes!(concat!(
                    "../../../kernels/inkling2_mix_pm_gfx1100/",
                    $m,
                    "_",
                    $code,
                    ".co"
                )),
                receipt: include_bytes!(concat!(
                    "../../../kernels/inkling2_mix_pm_gfx1100/",
                    $m,
                    "_",
                    $code,
                    ".receipt.json"
                )),
            },
        }
    };
}

/// The eight F32 shapes then the three Q8 shapes.
pub const MIX_GFX1100: [PinnedMixObject; 11] = [
    object!(
        "f32",
        "go0",
        "5dcdabf890a2491f5c92b25f0a3ddd76c52e0ca352e42740ba8b220d4010aeab"
    ),
    object!(
        "f32",
        "go3",
        "1b87269121e6e966ed10edffe746354d68caf6a79c0cabc3208cba556d65f248"
    ),
    object!(
        "f32",
        "go1_go1_go1",
        "6b863da1b735684a5c6bb8ab0523b6d102714baabea7c326197c912a9a776862"
    ),
    object!(
        "f32",
        "go1_gx1_gx1",
        "20de0243ea1c35dddfaf9894fdd14af8bc1febf3a7173b44f5eccbea4d6bb789"
    ),
    object!(
        "f32",
        "Rno0",
        "5540a1ad7e57fad1918af9d1513b4b013f7ddfd2a04fffc5bea23a71e747812d"
    ),
    object!(
        "f32",
        "Rno0no0no0",
        "609c9c84ddb34f860d8efca33ca7f95227a1adfd4625b006f9875e1c680228ad"
    ),
    object!(
        "f32",
        "Rno0_Rno0_Rno0",
        "b86dbc0ca97499aac365a36e901f9be45bbafb48cf55fe31ddd29d69813f7774"
    ),
    object!(
        "f32",
        "Rno0_Rno0_Rno0_Rno0",
        "f30bb70adf1da49ef587e6b94b1edc7f36e77f5dfdb65ea9ec6814e90b62b75d"
    ),
    object!(
        "q8",
        "go3",
        "47ca341ccedb318dc7c576ad08b2815008af115a57310d0eb76f1f37fc30eed6"
    ),
    object!(
        "q8",
        "go1_go1_go1",
        "cf9f77fc86f1264952beb3f20d913f954e982af1c19c88b795463ae7d15e5976"
    ),
    object!(
        "q8",
        "go1_gx1_gx1",
        "7913e889f9c9288953c667ddfa3b949a40a44952859bed4eb2051466e88ed669"
    ),
];

pub const HILO_DOWN_GFX1100: PinnedObject = PinnedObject {
    module: "inkling2_hilo_down_pm_gfx1100",
    symbol: "inkling2_hilo_down_pm_gfx1100",
    sha256: "523086849bce4d7e22d3720e90d160e5328e3dd631d0062d9a8646ed1d1e6186",
    image: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/down.hxaco"),
    receipt: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/down.receipt.json"),
};

pub const HILO_BLEND_GFX1100: PinnedObject = PinnedObject {
    module: "inkling2_hilo_blend_pm_gfx1100",
    symbol: "inkling2_hilo_blend_pm_gfx1100",
    sha256: "d40975bdc29ff96eb8d4fbd51c6804a79021185ba2d0bc765903db6c6b77ae3c",
    image: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/blend.hxaco"),
    receipt: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/blend.receipt.json"),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling2_mix_pm::shape::{module, symbol, Mode, Shape};
    use railgun::kernel::NodeFacts;
    use railgun_corpus::PinnedReceipt;
    use sha2::{Digest, Sha256};

    fn all() -> Vec<&'static PinnedObject> {
        let mut v: Vec<&PinnedObject> = MIX_GFX1100.iter().map(|m| &m.object).collect();
        v.push(&HILO_DOWN_GFX1100);
        v.push(&HILO_BLEND_GFX1100);
        v
    }

    fn hex(b: &[u8]) -> String {
        Sha256::digest(b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect()
    }

    #[test]
    fn pins_match_images() {
        for o in all() {
            assert_eq!(o.sha256, hex(o.image), "{}", o.module);
        }
    }

    #[test]
    fn receipts_admit_and_certify_symbol() {
        for o in all() {
            let pinned = PinnedReceipt::admit(o.module, ARCH, o.image, o.sha256, o.receipt)
                .unwrap_or_else(|e| panic!("{}: {e}", o.module));
            NodeFacts::from_pinned(&pinned, o.symbol)
                .unwrap_or_else(|e| panic!("{}: {e}", o.symbol));
        }
    }

    #[test]
    fn flipped_pin_is_refused() {
        for o in all() {
            let mut bad = o.sha256.to_string();
            let flipped = if bad.starts_with('0') { "1" } else { "0" };
            bad.replace_range(0..1, flipped);
            assert!(
                PinnedReceipt::admit(o.module, ARCH, o.image, &bad, o.receipt).is_err(),
                "{}",
                o.module
            );
        }
    }

    #[test]
    fn mix_names_follow_shape_codes() {
        for m in MIX_GFX1100.iter() {
            let shape = Shape::parse(m.code).unwrap();
            assert_eq!(shape.code(), m.code);
            let mode = match m.mode {
                "f32" => Mode::F32,
                "q8" => Mode::Q8,
                other => panic!("{other}"),
            };
            assert_eq!(mode.name(), m.mode);
            let tail = "gfx1100";
            let want_sym = symbol(&shape, mode).replace("gfx1151", tail);
            let want_mod = module(&shape, mode).replace("gfx1151", tail);
            assert_eq!(m.object.symbol, want_sym);
            assert_eq!(m.object.module, want_mod);
        }
    }
}
