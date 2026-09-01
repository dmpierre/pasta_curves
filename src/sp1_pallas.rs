//! Pallas scalar multiplication through SP1's `PALLAS_ADD` / `PALLAS_DOUBLE` precompiles.
//!
//! Only wired into the `Ep` (Pallas) instantiation of `new_curve_impl!`. `Eq` (Vesta) and
//! the two isogeny curves keep the portable loop: the precompile is constrained to
//! Pallas' modulus and `b = 5`, so pointing them at it would silently return garbage.

use crate::curves::Ep;
use crate::fields::{Fp, Fq};

/// Off-target: the portable double-and-add.
#[cfg(not(all(target_os = "zkvm", target_vendor = "succinct")))]
#[inline]
pub(crate) fn mul(point: &Ep, scalar: &Fq) -> Ep {
    point.mul_portable(scalar)
}

#[cfg(all(target_os = "zkvm", target_vendor = "succinct"))]
mod zkvm {
    use super::*;
    use crate::arithmetic::CurveAffine;
    use ff::{Field, PrimeField};
    use group::{prime::PrimeCurveAffine, Curve, Group};
    use subtle::ConstantTimeEq;
    use sp1_lib::pallas::{PallasPoint, N};
    use sp1_lib::utils::{AffinePoint, WeierstrassAffinePoint};

    /// `-G`: same x as the generator, y negated.
    const NEG_GENERATOR: [u64; N] = [
        0x992d30ed00000000,
        0x224698fc094cf91b,
        0x0000000000000000,
        0x4000000000000000,
        0x992d30ecffffffff,
        0x224698fc094cf91b,
        0x0000000000000000,
        0x4000000000000000,
    ];

    /// Montgomery field element to the canonical little-endian u64 limbs the precompile
    /// expects.
    #[inline]
    fn to_limbs(v: &Fp) -> [u64; 4] {
        let repr = v.to_repr();
        core::array::from_fn(|i| {
            u64::from_le_bytes(repr[i * 8..(i + 1) * 8].try_into().unwrap())
        })
    }

    #[inline]
    fn from_limbs(limbs: &[u64]) -> Fp {
        let mut repr = [0u8; 32];
        for (i, l) in limbs.iter().enumerate() {
            repr[i * 8..(i + 1) * 8].copy_from_slice(&l.to_le_bytes());
        }
        Fp::from_repr(repr).unwrap()
    }

    pub(super) fn mul(point: &Ep, scalar: &Fq) -> Ep {
        // The identity has no affine coordinates; [k]O = O for any k.
        if bool::from(point.is_identity()) {
            return Ep::identity();
        }

        // Points reaching this path (basepoint(), g_d) come from `from_bytes`, which
        // sets z = 1, so the affine coordinates can be read straight off. Anything else
        // (a hash-to-curve output, say) pays the usual inversion.
        let (xm, ym, zm) = point.coords_raw();
        let (x, y) = if bool::from(zm.ct_eq(&Fp::one())) {
            (xm, ym)
        } else {
            let affine = point.to_affine();
            let c = affine.coordinates().unwrap();
            (*c.x(), *c.y())
        };

        let mut base = PallasPoint::new({
            let (xl, yl) = (to_limbs(&x), to_limbs(&y));
            let mut limbs = [0u64; N];
            limbs[..4].copy_from_slice(&xl);
            limbs[4..].copy_from_slice(&yl);
            limbs
        });

        let mut acc = <PallasPoint as AffinePoint<{ N }>>::GENERATOR_T;
        let repr = scalar.to_repr();

        for i in 0..255usize {
            let bit = (repr[i / 8] >> (i % 8)) & 1;
            let mut sum = acc;
            sum.complete_add_assign(&base);

            let mask = (bit as u64).wrapping_neg();
            let (a, s) = (acc.limbs_ref(), sum.limbs_ref());
            let selected: [u64; N] = core::array::from_fn(|j| (a[j] & !mask) | (s[j] & mask));
            acc = PallasPoint::new(selected);

            base.double();
        }

        // Remove the blinding: acc currently holds [k]P + G.
        acc.complete_add_assign(&PallasPoint::new(NEG_GENERATOR));

        if acc.is_infinity() {
            return Ep::identity();
        }
        let limbs = acc.limbs_ref();
        Ep::from_affine_raw(from_limbs(&limbs[..4]), from_limbs(&limbs[4..]))
    }
}

#[cfg(all(target_os = "zkvm", target_vendor = "succinct"))]
#[inline]
pub(crate) fn mul(point: &Ep, scalar: &Fq) -> Ep {
    zkvm::mul(point, scalar)
}
