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

/// The F32-weight `down` twin: serves the dynamic conv taps `[32, 2304]` (F32 keep-list weights).
pub const HILO_DOWN_GFX1100: PinnedObject = PinnedObject {
    module: "inkling2_hilo_down_pm_gfx1100",
    symbol: "inkling2_hilo_down_pm_gfx1100",
    sha256: "523086849bce4d7e22d3720e90d160e5328e3dd631d0062d9a8646ed1d1e6186",
    image: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/down.hxaco"),
    receipt: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/down.receipt.json"),
};

/// The compact-F16 `down` twin: the loop controllers' down projection `[64, 4608]` (the weight operand is
/// the stored F16 halves, widened in register).
pub const HILO_DOWN_H_GFX1100: PinnedObject = PinnedObject {
    module: "inkling2_hilo_down_h_pm_gfx1100",
    symbol: "inkling2_hilo_down_h_pm_gfx1100",
    sha256: "5501a024fb3c07eb5fe9c1a883830ac247937708105a8d9ad394ed8cd0054efa",
    image: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/down_h.hxaco"),
    receipt: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/down_h.receipt.json"),
};

/// The controller up + blend twin: gain / forget are the compact F16 backing.
pub const HILO_BLEND_GFX1100: PinnedObject = PinnedObject {
    module: "inkling2_hilo_blend_pm_gfx1100",
    symbol: "inkling2_hilo_blend_pm_gfx1100",
    sha256: "e727fe87b1597bebf163e2098758876daa72fbf395bdc747797ea92ca799874d",
    image: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/blend.hxaco"),
    receipt: include_bytes!("../../../kernels/inkling2_hilo_pm_gfx1100/blend.receipt.json"),
};

/// The Inkling-2 router convert + SET twin: one node for the decode step's one-row `[128, 2304]` F16 router
/// projection (`convert_f32_to_f16` + `gemm_mw16_set_wmma`), bitwise equal (tier D, Proven). Pinned by the
/// `.co` digest.
pub const ROUTER_GFX1100: PinnedObject = PinnedObject {
    module: "inkling2_router_pm_gfx1100",
    symbol: "inkling2_router_f16_set_pm_gfx1100",
    sha256: "cf05b4d7add824df9f200c6d0f8043d9a04cd9ca0c6354aae7474fd1bb624505",
    image: include_bytes!("../../../kernels/inkling2_router_pm_gfx1100/router.co"),
    receipt: include_bytes!("../../../kernels/inkling2_router_pm_gfx1100/router.receipt.json"),
};

/// The only architecture the gfx1201 mix objects are certified for (lab-only: nothing binds them in the
/// product path, the eager decode body or a Redline tape).
pub const ARCH_GFX1201: &str = "gfx1201";

macro_rules! object1201 {
    ($m:literal, $code:literal, $sha:literal) => {
        PinnedMixObject {
            mode: $m,
            code: $code,
            object: PinnedObject {
                module: concat!("inkling2_mix_pm_", $m, "_", $code, "_gfx1201"),
                symbol: concat!("inkling2_fz_mix_norm_rot_", $m, "_pm_", $code, "_gfx1201"),
                sha256: $sha,
                image: include_bytes!(concat!(
                    "../../../kernels/inkling2_mix_pm_gfx1201/",
                    $m,
                    "_",
                    $code,
                    ".co"
                )),
                receipt: include_bytes!(concat!(
                    "../../../kernels/inkling2_mix_pm_gfx1201/",
                    $m,
                    "_",
                    $code,
                    ".receipt.json"
                )),
            },
        }
    };
}

/// The eight F32 shapes then the three Q8 shapes, gfx1201 (lab-only pins; Proven on the M1 family certs).
pub const MIX_GFX1201: [PinnedMixObject; 11] = [
    object1201!(
        "f32",
        "go0",
        "b9f4c9e83c39dcda4a9f44a593af83e39bd43d3462c9ef47349b19046b77feec"
    ),
    object1201!(
        "f32",
        "go3",
        "b6643b149bbcff810e50310cf27ada5e0b0984ee033af935532c28fe6f77fa79"
    ),
    object1201!(
        "f32",
        "go1_go1_go1",
        "3516a7e793785c71ad1b73ec413e1b23dbe023fc7ce44771b81312f7eb5c9570"
    ),
    object1201!(
        "f32",
        "go1_gx1_gx1",
        "c4a5020d36aef3f08b8f52600a73e75fe8bd2b1c0f3e9244f7fa6d99724807e8"
    ),
    object1201!(
        "f32",
        "Rno0",
        "ecefc4e8238dff92d029475996f1c29dd412d36fc22f5498a27b79d559866827"
    ),
    object1201!(
        "f32",
        "Rno0no0no0",
        "66aefc620d9eb147312a12846e6c348398260236ce6447e6de6ac093b0888632"
    ),
    object1201!(
        "f32",
        "Rno0_Rno0_Rno0",
        "df8e61ca5c92e60daeb0df8908868054ab5567172eb00596488eb083f9c02cd7"
    ),
    object1201!(
        "f32",
        "Rno0_Rno0_Rno0_Rno0",
        "fc04290a52b549ee34ddb05e8f8a247174c982740a1bd03f2c10567ef0533391"
    ),
    object1201!(
        "q8",
        "go3",
        "aacb0eb0b521ff32c42908eb366aa7183ba11c26399ef7cc10e0f4bd3f4e894c"
    ),
    object1201!(
        "q8",
        "go1_go1_go1",
        "b10088f124a56eefc22ef61a1ba7c59e9077f039433a7c787e235ebc018357a3"
    ),
    object1201!(
        "q8",
        "go1_gx1_gx1",
        "8e7a7261276e6fe28f2b1963327c8b69e4a07c0e2a09bfd6590f12e250f79c55"
    ),
];

/// The only architecture the Halo router twin is certified for.
pub const ARCH_GFX1151: &str = "gfx1151";

/// The Inkling-2 decode router projection twin of exact gfx1151 (`peacemaker-isa` `inkling2_router`): one launch
/// replaces `convert_f32_to_f16` + `gemm_mw16_set_wmma` at one row (`K = 2304`, `M % 16 == 0`). Lab-only: the
/// exact-gfx1151 owned decode scope binds it ([`crate::owned_subst::HALO_PINNED_OBJECTS`]); nothing outside that
/// scope, the eager decode body or a Redline tape ever launches it. The pin is the code object's digest and the
/// receipt is `railgun-cert certify`'s tier-D record of exactly that image.
pub const ROUTER_GFX1151: PinnedObject = PinnedObject {
    module: "inkling2_router_pm_gfx1151",
    symbol: "inkling2_router_f16_set_pm_gfx1151",
    sha256: "9ec67096a206b9d90c11b534c1c61539457b89b709a08286f412e5fed372af48",
    image: include_bytes!("../../../kernels/inkling2_router_pm_gfx1151/router.co"),
    receipt: include_bytes!("../../../kernels/inkling2_router_pm_gfx1151/router.receipt.json"),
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
        v.push(&HILO_DOWN_H_GFX1100);
        v.push(&HILO_BLEND_GFX1100);
        v.push(&ROUTER_GFX1100);
        v
    }

    fn all1201() -> Vec<&'static PinnedObject> {
        MIX_GFX1201.iter().map(|m| &m.object).collect()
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

    #[test]
    fn gfx1201_pins_match_images() {
        for o in all1201() {
            assert_eq!(o.sha256, hex(o.image), "{}", o.module);
        }
    }

    #[test]
    fn gfx1201_receipts_admit_and_certify_symbol() {
        for o in all1201() {
            let pinned = PinnedReceipt::admit(o.module, ARCH_GFX1201, o.image, o.sha256, o.receipt)
                .unwrap_or_else(|e| panic!("{}: {e}", o.module));
            NodeFacts::from_pinned(&pinned, o.symbol)
                .unwrap_or_else(|e| panic!("{}: {e}", o.symbol));
            // An object certified for gfx1201 is refused as gfx1100.
            assert!(PinnedReceipt::admit(o.module, ARCH, o.image, o.sha256, o.receipt).is_err());
        }
    }

    #[test]
    fn gfx1201_flipped_pin_is_refused() {
        for o in all1201() {
            let mut bad = o.sha256.to_string();
            let flipped = if bad.starts_with('0') { "1" } else { "0" };
            bad.replace_range(0..1, flipped);
            assert!(
                PinnedReceipt::admit(o.module, ARCH_GFX1201, o.image, &bad, o.receipt).is_err(),
                "{}",
                o.module
            );
        }
    }

    #[test]
    fn gfx1201_mix_names_follow_shape_codes() {
        for (m, g) in MIX_GFX1201.iter().zip(MIX_GFX1100.iter()) {
            assert_eq!((m.mode, m.code), (g.mode, g.code));
            let shape = Shape::parse(m.code).unwrap();
            let mode = match m.mode {
                "f32" => Mode::F32,
                "q8" => Mode::Q8,
                other => panic!("{other}"),
            };
            assert_eq!(
                m.object.symbol,
                symbol(&shape, mode).replace("gfx1151", "gfx1201")
            );
            assert_eq!(
                m.object.module,
                module(&shape, mode).replace("gfx1151", "gfx1201")
            );
        }
    }

    /// The receipt kernarg segment of every gfx1201 mix twin equals the explicit-pointer layout of its shape (the
    /// check `inkling2_mix_pm_register_gfx1201` runs at register time), and the 11 shape keys are distinct.
    #[test]
    fn gfx1201_receipt_segments_equal_shape_layouts() {
        let mut keys = std::collections::BTreeSet::new();
        for m in MIX_GFX1201.iter() {
            let shape = Shape::parse(m.code).unwrap();
            let pinned = PinnedReceipt::admit(
                m.object.module,
                ARCH_GFX1201,
                m.object.image,
                m.object.sha256,
                m.object.receipt,
            )
            .unwrap();
            let facts = NodeFacts::from_pinned(&pinned, m.object.symbol).unwrap();
            assert_eq!(
                facts.facts.segment_bytes,
                shape.layout().segment,
                "{}",
                m.object.symbol
            );
            assert!(
                keys.insert((m.mode, crate::inkling2_mix_pm::shape_key(&shape))),
                "{}",
                m.code
            );
        }
        assert_eq!(keys.len(), 11);
    }

    #[test]
    fn gfx1151_router_pin_matches_image() {
        assert_eq!(ROUTER_GFX1151.sha256, hex(ROUTER_GFX1151.image));
    }

    #[test]
    fn gfx1151_router_receipt_admits_and_certifies_symbol() {
        let o = &ROUTER_GFX1151;
        let pinned = PinnedReceipt::admit(o.module, ARCH_GFX1151, o.image, o.sha256, o.receipt)
            .unwrap_or_else(|e| panic!("{}: {e}", o.module));
        NodeFacts::from_pinned(&pinned, o.symbol).unwrap_or_else(|e| panic!("{}: {e}", o.symbol));
        // Certified for gfx1151 only: refused as gfx1100 or gfx1201.
        for other in [ARCH, ARCH_GFX1201] {
            assert!(PinnedReceipt::admit(o.module, other, o.image, o.sha256, o.receipt).is_err());
        }
        // A flipped pin is refused.
        let mut bad = o.sha256.to_string();
        let flipped = if bad.starts_with('0') { "1" } else { "0" };
        bad.replace_range(0..1, flipped);
        assert!(PinnedReceipt::admit(o.module, ARCH_GFX1151, o.image, &bad, o.receipt).is_err());
    }

    #[test]
    fn gfx1151_router_names_follow_the_emitter() {
        use peacemaker_isa::kernels::inkling2_router as isa;
        use peacemaker_isa::Arch;
        assert_eq!(ROUTER_GFX1151.symbol, isa::symbol(Arch::Gfx1151));
        assert_eq!(ROUTER_GFX1151.module, isa::module(Arch::Gfx1151));
    }
}
