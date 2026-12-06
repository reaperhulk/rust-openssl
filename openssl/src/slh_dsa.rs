//! SLH-DSA, the Stateless Hash-Based Digital Signature Algorithm.
//!
//! SLH-DSA is a post-quantum signature scheme standardized in [FIPS 205].
//! It is available on OpenSSL 3.5+ (via the default provider) and on
//! BoringSSL.
//!
//! FIPS 205 defines a number of parameter sets, represented here by
//! [`ParameterSet`]. Currently only `SLH-DSA-SHA2-128s` is supported, since
//! it is the only parameter set available on every supported backend.
//!
//! Only the "pure" signing mode (FIPS 205 §10.2) is supported, with an
//! optional context string of at most 255 bytes.
//!
//! An [`SlhDsa`] key is a thin wrapper around a [`PKey`], and can be
//! converted to and from one to make use of the rest of the `PKey` API
//! (e.g. PKCS#8 and SubjectPublicKeyInfo serialization).
//!
//! # Examples
//!
//! ```
//! use openssl::slh_dsa::{ParameterSet, SlhDsa};
//!
//! let key = SlhDsa::generate(ParameterSet::SHA2_128S).unwrap();
//! let signature = key.sign(b"hello world", b"my context").unwrap();
//! assert_eq!(signature.len(), ParameterSet::SHA2_128S.signature_len());
//!
//! let public_key = SlhDsa::public_key_from_raw_bytes(
//!     ParameterSet::SHA2_128S,
//!     &key.raw_public_key().unwrap(),
//! )
//! .unwrap();
//! assert!(public_key
//!     .verify(b"hello world", b"my context", &signature)
//!     .unwrap());
//! ```
//!
//! [FIPS 205]: https://csrc.nist.gov/pubs/fips/205/final
use std::ffi::CStr;
use std::fmt;

#[cfg(boringssl)]
use crate::cvt_p;
use crate::error::ErrorStack;
#[cfg(ossl350)]
use crate::pkey::KeyType;
use crate::pkey::{HasPrivate, HasPublic, PKey, PKeyRef, Private, Public};
use foreign_types::ForeignType;

/// The maximum length of a context string, per FIPS 205 §10.2.
pub const MAX_CONTEXT_STRING_LEN: usize = 255;

/// An SLH-DSA parameter set, as defined in FIPS 205 §11.
///
/// More parameter sets may be added in the future.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct ParameterSet(Inner);

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
enum Inner {
    Sha2_128s,
}

/// Static description of a parameter set. Adding a parameter set means
/// adding a variant to `Inner`, a constant to `ParameterSet`, and one of
/// these.
struct Info {
    name: &'static CStr,
    public_key_len: usize,
    private_key_len: usize,
    signature_len: usize,
    #[cfg(boringssl)]
    boring: boring::Functions,
}

static SHA2_128S: Info = Info {
    name: c"SLH-DSA-SHA2-128s",
    public_key_len: 32,
    private_key_len: 64,
    signature_len: 7856,
    #[cfg(boringssl)]
    boring: boring::Functions {
        id: ffi::EVP_PKEY_SLH_DSA_SHA2_128S as libc::c_int,
        alg: ffi::EVP_pkey_slh_dsa_sha2_128s,
        generate_key_from_seed: ffi::SLHDSA_SHA2_128S_generate_key_from_seed,
    },
};

impl ParameterSet {
    /// `SLH-DSA-SHA2-128s`: SHA-2 based, category 1, small signatures.
    pub const SHA2_128S: ParameterSet = ParameterSet(Inner::Sha2_128s);

    /// All parameter sets supported by this build.
    const ALL: &'static [ParameterSet] = &[ParameterSet::SHA2_128S];

    fn info(&self) -> &'static Info {
        match self.0 {
            Inner::Sha2_128s => &SHA2_128S,
        }
    }

    /// Returns the name of the parameter set, as used by FIPS 205 and
    /// OpenSSL, e.g. `"SLH-DSA-SHA2-128s"`.
    pub fn name(&self) -> &'static str {
        self.info().name.to_str().unwrap()
    }

    /// Returns the length of a raw public key in bytes.
    pub fn public_key_len(&self) -> usize {
        self.info().public_key_len
    }

    /// Returns the length of a raw private key in bytes.
    pub fn private_key_len(&self) -> usize {
        self.info().private_key_len
    }

    /// Returns the length of a signature in bytes.
    pub fn signature_len(&self) -> usize {
        self.info().signature_len
    }

    /// Returns the [`KeyType`] for this parameter set, for use with the
    /// generic [`PKey`] APIs.
    #[cfg(ossl350)]
    pub fn key_type(&self) -> KeyType {
        match self.0 {
            Inner::Sha2_128s => KeyType::SLH_DSA_SHA2_128S,
        }
    }

    /// Returns the parameter set of `pkey`, or `None` if it is not an
    /// SLH-DSA key of a supported parameter set.
    pub fn from_pkey<T>(pkey: &PKeyRef<T>) -> Option<ParameterSet> {
        ParameterSet::ALL.iter().copied().find(|p| p.matches(pkey))
    }

    #[cfg(ossl350)]
    fn matches<T>(&self, pkey: &PKeyRef<T>) -> bool {
        pkey.is_a(self.key_type())
    }

    #[cfg(boringssl)]
    fn matches<T>(&self, pkey: &PKeyRef<T>) -> bool {
        pkey.id().as_raw() == self.info().boring.id
    }
}

/// An SLH-DSA key.
///
/// `T` is either [`Public`] or [`Private`], as with the other key types in
/// this crate.
pub struct SlhDsa<T> {
    params: ParameterSet,
    pkey: PKey<T>,
}

impl<T> Clone for SlhDsa<T> {
    fn clone(&self) -> Self {
        SlhDsa {
            params: self.params,
            pkey: self.pkey.clone(),
        }
    }
}

impl<T> fmt::Debug for SlhDsa<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlhDsa")
            .field("parameter_set", &self.params.name())
            .finish_non_exhaustive()
    }
}

impl<T> SlhDsa<T> {
    /// Returns the parameter set of this key.
    pub fn parameter_set(&self) -> ParameterSet {
        self.params
    }

    /// Returns a reference to the underlying [`PKey`].
    pub fn as_pkey(&self) -> &PKeyRef<T> {
        &self.pkey
    }

    /// Wraps an existing [`PKey`], which must be an SLH-DSA key of a
    /// parameter set supported by this module.
    ///
    /// Use [`ParameterSet::from_pkey`] to check whether a key is supported
    /// without consuming it.
    pub fn from_pkey(pkey: PKey<T>) -> Result<SlhDsa<T>, ErrorStack> {
        let params = ParameterSet::from_pkey(&pkey)
            .ok_or_else(|| ErrorStack::internal_error("not a supported SLH-DSA key"))?;
        Ok(SlhDsa { params, pkey })
    }

    /// Returns the underlying [`PKey`].
    pub fn into_pkey(self) -> PKey<T> {
        self.pkey
    }
}

impl<T> TryFrom<PKey<T>> for SlhDsa<T> {
    type Error = ErrorStack;

    fn try_from(pkey: PKey<T>) -> Result<SlhDsa<T>, ErrorStack> {
        SlhDsa::from_pkey(pkey)
    }
}

impl<T> From<SlhDsa<T>> for PKey<T> {
    fn from(key: SlhDsa<T>) -> PKey<T> {
        key.into_pkey()
    }
}

impl SlhDsa<Private> {
    /// Generates a new random private key.
    pub fn generate(params: ParameterSet) -> Result<SlhDsa<Private>, ErrorStack> {
        #[cfg(ossl350)]
        let pkey = {
            let mut ctx = crate::pkey_ctx::PkeyCtx::new_from_name(None, params.key_type(), None)?;
            ctx.keygen_init()?;
            ctx.keygen()?
        };
        #[cfg(boringssl)]
        let pkey = unsafe {
            ffi::init();
            PKey::from_ptr(cvt_p(ffi::EVP_PKEY_generate_from_alg((params
                .info()
                .boring
                .alg)(
            )))?)
        };
        Ok(SlhDsa { params, pkey })
    }

    /// Creates a private key from its raw byte representation, as defined
    /// in FIPS 205 §9.1 (`SK.seed || SK.prf || PK.seed || PK.root`).
    ///
    /// Errors if `bytes` is not exactly [`ParameterSet::private_key_len`]
    /// bytes long. The public half embedded in `bytes` is *not* checked
    /// against the private half; use [`SlhDsa::check_key`] for that.
    pub fn private_key_from_raw_bytes(
        params: ParameterSet,
        bytes: &[u8],
    ) -> Result<SlhDsa<Private>, ErrorStack> {
        if bytes.len() != params.private_key_len() {
            return Err(ErrorStack::internal_error(
                "invalid SLH-DSA private key length",
            ));
        }
        #[cfg(ossl350)]
        let pkey = PKey::private_key_from_raw_bytes_ex(None, params.key_type(), None, bytes)?;
        #[cfg(boringssl)]
        let pkey = unsafe {
            ffi::init();
            PKey::from_ptr(cvt_p(ffi::EVP_PKEY_from_raw_private_key(
                (params.info().boring.alg)(),
                bytes.as_ptr(),
                bytes.len(),
            ))?)
        };
        Ok(SlhDsa { params, pkey })
    }
}

impl SlhDsa<Public> {
    /// Creates a public key from its raw byte representation, as defined
    /// in FIPS 205 §9.1 (`PK.seed || PK.root`).
    ///
    /// Errors if `bytes` is not exactly [`ParameterSet::public_key_len`]
    /// bytes long.
    pub fn public_key_from_raw_bytes(
        params: ParameterSet,
        bytes: &[u8],
    ) -> Result<SlhDsa<Public>, ErrorStack> {
        if bytes.len() != params.public_key_len() {
            return Err(ErrorStack::internal_error(
                "invalid SLH-DSA public key length",
            ));
        }
        #[cfg(ossl350)]
        let pkey = PKey::public_key_from_raw_bytes_ex(None, params.key_type(), None, bytes)?;
        #[cfg(boringssl)]
        let pkey = unsafe {
            ffi::init();
            PKey::from_ptr(cvt_p(ffi::EVP_PKEY_from_raw_public_key(
                (params.info().boring.alg)(),
                bytes.as_ptr(),
                bytes.len(),
            ))?)
        };
        Ok(SlhDsa { params, pkey })
    }
}

impl<T: HasPublic> SlhDsa<T> {
    /// Returns the raw public key, as defined in FIPS 205 §9.1.
    pub fn raw_public_key(&self) -> Result<Vec<u8>, ErrorStack> {
        self.pkey.raw_public_key()
    }

    /// Returns the public half of this key.
    pub fn public_key(&self) -> Result<SlhDsa<Public>, ErrorStack> {
        SlhDsa::public_key_from_raw_bytes(self.params, &self.raw_public_key()?)
    }

    /// Verifies `signature` over `message` with the given `context` string
    /// (which may be empty), using the "pure" SLH-DSA verification
    /// algorithm (FIPS 205 Algorithm 24).
    ///
    /// Returns `Ok(false)` if the signature is invalid. Errors if `context`
    /// is longer than [`MAX_CONTEXT_STRING_LEN`] bytes.
    pub fn verify(
        &self,
        message: &[u8],
        context: &[u8],
        signature: &[u8],
    ) -> Result<bool, ErrorStack> {
        check_context(context)?;
        let mut md_ctx = crate::md_ctx::MdCtx::new()?;
        let pkey_ctx = md_ctx.digest_verify_init(None, &self.pkey)?;
        if !context.is_empty() {
            pkey_ctx.set_context_string(context)?;
        }
        unsafe {
            match ffi::EVP_DigestVerify(
                md_ctx.as_ptr(),
                signature.as_ptr(),
                signature.len(),
                message.as_ptr(),
                message.len(),
            ) {
                1 => Ok(true),
                0 => {
                    // Discard the errors left behind by a bad signature.
                    ErrorStack::get();
                    Ok(false)
                }
                _ => Err(ErrorStack::get()),
            }
        }
    }
}

impl<T: HasPrivate> SlhDsa<T> {
    /// Returns the raw private key, as defined in FIPS 205 §9.1.
    pub fn raw_private_key(&self) -> Result<Vec<u8>, ErrorStack> {
        self.pkey.raw_private_key()
    }

    /// Checks that the public half of the key (`PK.root`) is consistent
    /// with the private half, by recomputing it.
    ///
    /// Keys loaded from raw bytes or from an encoded form are not checked
    /// on import. Returns `Ok(false)` for an inconsistent key. This is
    /// expensive: it costs about as much as generating a key.
    pub fn check_key(&self) -> Result<bool, ErrorStack> {
        #[cfg(ossl350)]
        {
            crate::pkey_ctx::PkeyCtx::new(&self.pkey)?.check()
        }
        #[cfg(boringssl)]
        {
            boring::check_key(self.params, &self.pkey)
        }
    }

    /// Signs `message` with the given `context` string (which may be
    /// empty), using the hedged "pure" SLH-DSA signing algorithm (FIPS 205
    /// Algorithm 22).
    ///
    /// Errors if `context` is longer than [`MAX_CONTEXT_STRING_LEN`] bytes.
    pub fn sign(&self, message: &[u8], context: &[u8]) -> Result<Vec<u8>, ErrorStack> {
        check_context(context)?;
        let mut md_ctx = crate::md_ctx::MdCtx::new()?;
        let pkey_ctx = md_ctx.digest_sign_init(None, &self.pkey)?;
        if !context.is_empty() {
            pkey_ctx.set_context_string(context)?;
        }
        let mut signature = vec![];
        md_ctx.digest_sign_to_vec(message, &mut signature)?;
        if signature.len() != self.params.signature_len() {
            return Err(ErrorStack::internal_error(
                "unexpected SLH-DSA signature length",
            ));
        }
        Ok(signature)
    }
}

fn check_context(context: &[u8]) -> Result<(), ErrorStack> {
    if context.len() > MAX_CONTEXT_STRING_LEN {
        return Err(ErrorStack::internal_error(
            "SLH-DSA context string too long",
        ));
    }
    Ok(())
}

#[cfg(boringssl)]
mod boring {
    use super::ParameterSet;
    use crate::error::ErrorStack;
    use crate::pkey::{HasPrivate, PKeyRef};
    use libc::{c_int, c_void};

    /// The BoringSSL objects implementing a parameter set.
    pub(super) struct Functions {
        /// The `EVP_PKEY_id` of keys of this parameter set.
        pub(super) id: c_int,
        pub(super) alg: unsafe extern "C" fn() -> *const ffi::EVP_PKEY_ALG,
        /// Derives a key pair from the first `3n` bytes of a private key
        /// (`SK.seed || SK.prf || PK.seed`).
        pub(super) generate_key_from_seed: unsafe extern "C" fn(*mut u8, *mut u8, *const u8),
    }

    /// Owned key bytes that are cleansed on drop.
    struct Secret(Vec<u8>);

    impl Drop for Secret {
        fn drop(&mut self) {
            unsafe { ffi::OPENSSL_cleanse(self.0.as_mut_ptr() as *mut c_void, self.0.len()) };
        }
    }

    pub(super) fn check_key<T: HasPrivate>(
        params: ParameterSet,
        pkey: &PKeyRef<T>,
    ) -> Result<bool, ErrorStack> {
        let info = params.info();
        let private = Secret(pkey.raw_private_key()?);
        if private.0.len() != info.private_key_len {
            return Ok(false);
        }
        let mut public = vec![0; info.public_key_len];
        let mut expected = Secret(vec![0; info.private_key_len]);
        unsafe {
            (info.boring.generate_key_from_seed)(
                public.as_mut_ptr(),
                expected.0.as_mut_ptr(),
                private.0.as_ptr(),
            )
        };
        Ok(crate::memcmp::eq(&expected.0, &private.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_set_lengths() {
        let p = ParameterSet::SHA2_128S;
        assert_eq!(p.name(), "SLH-DSA-SHA2-128s");
        assert_eq!(p.public_key_len(), 32);
        assert_eq!(p.private_key_len(), 64);
        assert_eq!(p.signature_len(), 7856);
        #[cfg(boringssl)]
        {
            assert_eq!(
                p.public_key_len(),
                ffi::SLHDSA_SHA2_128S_PUBLIC_KEY_BYTES as usize
            );
            assert_eq!(
                p.private_key_len(),
                ffi::SLHDSA_SHA2_128S_PRIVATE_KEY_BYTES as usize
            );
            assert_eq!(
                p.signature_len(),
                ffi::SLHDSA_SHA2_128S_SIGNATURE_BYTES as usize
            );
        }
    }

    #[test]
    fn sign_verify_roundtrip() {
        let p = ParameterSet::SHA2_128S;
        let key = SlhDsa::generate(p).unwrap();
        assert_eq!(key.parameter_set(), p);
        assert_eq!(key.raw_private_key().unwrap().len(), p.private_key_len());
        assert!(key.check_key().unwrap());

        let public = key.public_key().unwrap();
        assert_eq!(
            public.raw_public_key().unwrap(),
            key.raw_public_key().unwrap()
        );
        assert_eq!(public.raw_public_key().unwrap().len(), p.public_key_len());

        for context in [&b""[..], b"context"] {
            let sig = key.sign(b"message", context).unwrap();
            assert_eq!(sig.len(), p.signature_len());
            assert!(public.verify(b"message", context, &sig).unwrap());
            assert!(key.verify(b"message", context, &sig).unwrap());
            assert!(!public.verify(b"other message", context, &sig).unwrap());
            assert!(!public.verify(b"message", b"other context", &sig).unwrap());
            assert!(!public.verify(b"message", context, &sig[1..]).unwrap());
            let mut bad = sig.clone();
            bad[0] ^= 1;
            assert!(!public.verify(b"message", context, &bad).unwrap());
        }

        // A different key must not verify.
        let other = SlhDsa::generate(p).unwrap();
        let sig = key.sign(b"message", b"").unwrap();
        assert!(!other.verify(b"message", b"", &sig).unwrap());
    }

    #[test]
    fn raw_bytes_roundtrip() {
        let p = ParameterSet::SHA2_128S;
        let key = SlhDsa::generate(p).unwrap();
        let raw = key.raw_private_key().unwrap();
        let key2 = SlhDsa::private_key_from_raw_bytes(p, &raw).unwrap();
        assert_eq!(key2.raw_private_key().unwrap(), raw);
        assert_eq!(
            key2.raw_public_key().unwrap(),
            key.raw_public_key().unwrap()
        );

        let sig = key2.sign(b"message", b"").unwrap();
        assert!(key.verify(b"message", b"", &sig).unwrap());
    }

    #[test]
    fn invalid_lengths() {
        let p = ParameterSet::SHA2_128S;
        assert!(SlhDsa::private_key_from_raw_bytes(p, &[0; 63]).is_err());
        assert!(SlhDsa::private_key_from_raw_bytes(p, &[0; 65]).is_err());
        assert!(SlhDsa::public_key_from_raw_bytes(p, &[0; 31]).is_err());
        assert!(SlhDsa::public_key_from_raw_bytes(p, &[0; 33]).is_err());

        let key = SlhDsa::generate(p).unwrap();
        let long = [0u8; MAX_CONTEXT_STRING_LEN + 1];
        let max = [0u8; MAX_CONTEXT_STRING_LEN];
        assert!(key.sign(b"message", &long).is_err());
        let sig = key.sign(b"message", &max).unwrap();
        assert!(key.verify(b"message", &max, &sig).unwrap());
        assert!(key.verify(b"message", &long, &sig).is_err());
    }

    #[test]
    fn check_key_rejects_inconsistent_keys() {
        let p = ParameterSet::SHA2_128S;
        let good = acvp_vectors().remove(0).sk;
        // Corrupt PK.root, then SK.seed: either way the stored PK.root no
        // longer matches the one derived from the seeds.
        for i in [63, 0] {
            let mut bad = good.clone();
            bad[i] ^= 1;
            let key = SlhDsa::private_key_from_raw_bytes(p, &bad).unwrap();
            assert!(!key.check_key().unwrap());
        }
        assert!(ErrorStack::get().errors().is_empty());
    }

    #[test]
    fn pkey_conversions() {
        let key = SlhDsa::generate(ParameterSet::SHA2_128S).unwrap();
        assert_eq!(
            ParameterSet::from_pkey(key.as_pkey()),
            Some(ParameterSet::SHA2_128S)
        );
        #[cfg(ossl350)]
        assert!(key.as_pkey().is_a(KeyType::SLH_DSA_SHA2_128S));

        let der = key.as_pkey().private_key_to_pkcs8().unwrap();
        let spki = key.as_pkey().public_key_to_der().unwrap();
        // BoringSSL's default PKCS#8/SPKI parsers don't include SLH-DSA;
        // callers must parse with an explicit EVP_PKEY_ALG list there.
        #[cfg(ossl350)]
        {
            let pkey = PKey::private_key_from_pkcs8(&der).unwrap();
            let key2 = SlhDsa::try_from(pkey).unwrap();
            assert_eq!(key2.parameter_set(), ParameterSet::SHA2_128S);
            assert_eq!(
                key2.raw_private_key().unwrap(),
                key.raw_private_key().unwrap()
            );

            let public = SlhDsa::from_pkey(PKey::public_key_from_der(&spki).unwrap()).unwrap();
            let sig = key.sign(b"message", b"").unwrap();
            assert!(public.verify(b"message", b"", &sig).unwrap());
        }
        // id-slh-dsa-sha2-128s (RFC 9909) is 2.16.840.1.101.3.4.3.20.
        let oid = [
            0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x14,
        ];
        assert!(der.windows(oid.len()).any(|w| w == oid));
        assert!(spki.windows(oid.len()).any(|w| w == oid));

        let pkey: PKey<Private> = key.into();
        assert_eq!(
            ParameterSet::from_pkey(&pkey),
            Some(ParameterSet::SHA2_128S)
        );

        let ed = PKey::generate_ed25519().unwrap();
        assert_eq!(ParameterSet::from_pkey(&ed), None);
        assert!(SlhDsa::from_pkey(ed).is_err());
        assert!(ErrorStack::get().errors().is_empty());
    }

    struct AcvpVector {
        tc_id: String,
        sk: Vec<u8>,
        pk: Vec<u8>,
        msg: Vec<u8>,
        ctx: Vec<u8>,
        sig: Vec<u8>,
    }

    /// Two deterministic ACVP signatures: one with an empty context (the
    /// path that skips `set_context_string`) and one with a non-empty one.
    fn acvp_vectors() -> Vec<AcvpVector> {
        let data = include_str!("../test/slh-dsa-sha2-128s-acvp.txt");
        let mut vectors = vec![];
        for block in data.split("\n\n") {
            let fields: std::collections::HashMap<&str, &str> = block
                .lines()
                .filter(|l| !l.starts_with('#') && !l.is_empty())
                .map(|l| {
                    let (k, v) = l.split_once('=').unwrap();
                    (k.trim(), v.trim())
                })
                .collect();
            if fields.is_empty() {
                continue;
            }
            let bytes = |k: &str| hex::decode(fields[k]).unwrap();
            vectors.push(AcvpVector {
                tc_id: fields["tcId"].to_string(),
                sk: bytes("sk"),
                pk: bytes("pk"),
                msg: bytes("msg"),
                ctx: bytes("ctx"),
                sig: bytes("sig"),
            });
        }
        assert_eq!(vectors.len(), 2);
        assert!(vectors.iter().any(|v| v.ctx.is_empty()));
        assert!(vectors.iter().any(|v| !v.ctx.is_empty()));
        vectors
    }

    /// Returns a context string that differs from `ctx`.
    fn other_context(ctx: &[u8]) -> Vec<u8> {
        if ctx.is_empty() {
            vec![0]
        } else {
            let mut other = ctx.to_vec();
            other[0] ^= 1;
            other
        }
    }

    #[test]
    fn acvp_keys() {
        let p = ParameterSet::SHA2_128S;
        for v in acvp_vectors() {
            let key = SlhDsa::private_key_from_raw_bytes(p, &v.sk).unwrap();
            assert!(key.check_key().unwrap(), "tcId {}", v.tc_id);
            assert_eq!(key.raw_public_key().unwrap(), v.pk, "tcId {}", v.tc_id);
        }
    }

    #[test]
    fn acvp_verify() {
        let p = ParameterSet::SHA2_128S;
        for v in acvp_vectors() {
            let public = SlhDsa::public_key_from_raw_bytes(p, &v.pk).unwrap();
            assert!(
                public.verify(&v.msg, &v.ctx, &v.sig).unwrap(),
                "tcId {}",
                v.tc_id
            );
            // The context string is bound into the signature: any other
            // context, including the empty one, must be rejected.
            assert!(
                !public
                    .verify(&v.msg, &other_context(&v.ctx), &v.sig)
                    .unwrap(),
                "tcId {}",
                v.tc_id
            );
            if !v.ctx.is_empty() {
                assert!(
                    !public.verify(&v.msg, b"", &v.sig).unwrap(),
                    "tcId {}",
                    v.tc_id
                );
            }
        }
        assert!(ErrorStack::get().errors().is_empty());
    }

    /// `SlhDsa::sign` is randomized, so its output can't be compared with
    /// the vectors. Instead check that it verifies, with the verifier
    /// checked against the vectors above, only under the same context.
    #[test]
    fn acvp_sign() {
        let p = ParameterSet::SHA2_128S;
        for v in acvp_vectors() {
            let key = SlhDsa::private_key_from_raw_bytes(p, &v.sk).unwrap();
            let public = SlhDsa::public_key_from_raw_bytes(p, &v.pk).unwrap();
            let sig = key.sign(&v.msg, &v.ctx).unwrap();
            assert!(
                public.verify(&v.msg, &v.ctx, &sig).unwrap(),
                "tcId {}",
                v.tc_id
            );
            assert!(
                !public.verify(&v.msg, &other_context(&v.ctx), &sig).unwrap(),
                "tcId {}",
                v.tc_id
            );
        }
    }

    /// OpenSSL can sign deterministically, so there the signatures can be
    /// reproduced exactly. This sets the context the same way
    /// `SlhDsa::sign` does.
    #[test]
    #[cfg(ossl350)]
    fn acvp_sign_exact() {
        use crate::cvt;
        use crate::md_ctx::MdCtx;
        use crate::ossl_param::OsslParamBuilder;
        use foreign_types::ForeignTypeRef;

        let p = ParameterSet::SHA2_128S;
        for v in acvp_vectors() {
            let key = SlhDsa::private_key_from_raw_bytes(p, &v.sk).unwrap();
            let mut md_ctx = MdCtx::new().unwrap();
            let pkey_ctx = md_ctx.digest_sign_init(None, key.as_pkey()).unwrap();
            if !v.ctx.is_empty() {
                pkey_ctx.set_context_string(&v.ctx).unwrap();
            }

            let mut builder = OsslParamBuilder::new().unwrap();
            builder.add_int(c"deterministic", 1).unwrap();
            let params = builder.to_param().unwrap();
            unsafe {
                cvt(ffi::EVP_PKEY_CTX_set_params(
                    pkey_ctx.as_ptr(),
                    params.as_ptr(),
                ))
                .unwrap();
            }

            let mut sig = vec![];
            md_ctx.digest_sign_to_vec(&v.msg, &mut sig).unwrap();
            assert!(sig == v.sig, "tcId {}", v.tc_id);
        }
    }
}
