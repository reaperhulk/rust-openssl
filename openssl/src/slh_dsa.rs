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
//! On OpenSSL an [`SlhDsa`] key is a thin wrapper around a [`PKey`], and can
//! be converted to and from one to make use of the rest of the `PKey` API
//! (e.g. DER/PEM serialization). On BoringSSL SLH-DSA is not exposed through
//! `EVP_PKEY`, so keys are held as raw bytes and only the methods on
//! [`SlhDsa`] are available.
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
use std::marker::PhantomData;

use crate::error::ErrorStack;
use crate::pkey::{HasPrivate, HasPublic, Private, Public};
#[cfg(ossl350)]
use crate::pkey::{KeyType, PKey, PKeyRef};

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

/// Static description of a parameter set and, on BoringSSL, the functions
/// that implement it. Adding a parameter set means adding a variant to
/// `Inner`, a constant to `ParameterSet`, and one of these.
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
        generate_key: ffi::SLHDSA_SHA2_128S_generate_key,
        public_from_private: ffi::SLHDSA_SHA2_128S_public_from_private,
        sign: ffi::SLHDSA_SHA2_128S_sign,
        verify: ffi::SLHDSA_SHA2_128S_verify,
    },
};

impl ParameterSet {
    /// `SLH-DSA-SHA2-128s`: SHA-2 based, category 1, small signatures.
    pub const SHA2_128S: ParameterSet = ParameterSet(Inner::Sha2_128s);

    /// All parameter sets supported by this build.
    #[cfg(ossl350)]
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
}

/// An SLH-DSA key.
///
/// `T` is either [`Public`] or [`Private`], as with the other key types in
/// this crate.
pub struct SlhDsa<T> {
    params: ParameterSet,
    #[cfg(ossl350)]
    pkey: PKey<T>,
    #[cfg(boringssl)]
    key: boring::Key,
    _p: PhantomData<T>,
}

impl<T> Clone for SlhDsa<T> {
    fn clone(&self) -> Self {
        SlhDsa {
            params: self.params,
            #[cfg(ossl350)]
            pkey: self.pkey.clone(),
            #[cfg(boringssl)]
            key: self.key.clone(),
            _p: PhantomData,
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
}

impl SlhDsa<Private> {
    /// Generates a new random private key.
    pub fn generate(params: ParameterSet) -> Result<SlhDsa<Private>, ErrorStack> {
        #[cfg(ossl350)]
        {
            let mut ctx = crate::pkey_ctx::PkeyCtx::new_from_name(None, params.key_type(), None)?;
            ctx.keygen_init()?;
            let pkey = ctx.keygen()?;
            Ok(SlhDsa::from_parts(params, pkey))
        }
        #[cfg(boringssl)]
        {
            Ok(SlhDsa::from_parts(params, boring::Key::generate(params)))
        }
    }

    /// Creates a private key from its raw byte representation, as defined
    /// in FIPS 205 §9.1 (`SK.seed || SK.prf || PK.seed || PK.root`).
    ///
    /// Errors if `bytes` is not exactly
    /// [`ParameterSet::private_key_len`] bytes long.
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
        {
            let pkey = PKey::private_key_from_raw_bytes_ex(None, params.key_type(), None, bytes)?;
            Ok(SlhDsa::from_parts(params, pkey))
        }
        #[cfg(boringssl)]
        {
            Ok(SlhDsa::from_parts(
                params,
                boring::Key::from_private(params, bytes),
            ))
        }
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
        {
            let pkey = PKey::public_key_from_raw_bytes_ex(None, params.key_type(), None, bytes)?;
            Ok(SlhDsa::from_parts(params, pkey))
        }
        #[cfg(boringssl)]
        {
            Ok(SlhDsa::from_parts(params, boring::Key::from_public(bytes)))
        }
    }
}

impl<T: HasPublic> SlhDsa<T> {
    /// Returns the raw public key, as defined in FIPS 205 §9.1.
    pub fn raw_public_key(&self) -> Result<Vec<u8>, ErrorStack> {
        #[cfg(ossl350)]
        {
            self.pkey.raw_public_key()
        }
        #[cfg(boringssl)]
        {
            Ok(self.key.public.clone())
        }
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
        #[cfg(ossl350)]
        {
            ossl::verify(&self.pkey, message, context, signature)
        }
        #[cfg(boringssl)]
        {
            Ok(self.key.verify(self.params, message, context, signature))
        }
    }
}

impl<T: HasPrivate> SlhDsa<T> {
    /// Returns the raw private key, as defined in FIPS 205 §9.1.
    pub fn raw_private_key(&self) -> Result<Vec<u8>, ErrorStack> {
        #[cfg(ossl350)]
        {
            self.pkey.raw_private_key()
        }
        #[cfg(boringssl)]
        {
            Ok(self.key.private().to_vec())
        }
    }

    /// Signs `message` with the given `context` string (which may be
    /// empty), using the hedged "pure" SLH-DSA signing algorithm (FIPS 205
    /// Algorithm 22).
    ///
    /// Errors if `context` is longer than [`MAX_CONTEXT_STRING_LEN`] bytes.
    pub fn sign(&self, message: &[u8], context: &[u8]) -> Result<Vec<u8>, ErrorStack> {
        check_context(context)?;
        #[cfg(ossl350)]
        {
            ossl::sign(&self.pkey, message, context)
        }
        #[cfg(boringssl)]
        {
            self.key.sign(self.params, message, context)
        }
    }
}

impl<T> SlhDsa<T> {
    #[cfg(ossl350)]
    fn from_parts(params: ParameterSet, pkey: PKey<T>) -> SlhDsa<T> {
        SlhDsa {
            params,
            pkey,
            _p: PhantomData,
        }
    }

    #[cfg(boringssl)]
    fn from_parts(params: ParameterSet, key: boring::Key) -> SlhDsa<T> {
        SlhDsa {
            params,
            key,
            _p: PhantomData,
        }
    }
}

#[cfg(ossl350)]
impl<T> SlhDsa<T> {
    /// Returns a reference to the underlying [`PKey`].
    pub fn as_pkey(&self) -> &PKeyRef<T> {
        &self.pkey
    }

    /// Wraps an existing [`PKey`], which must be an SLH-DSA key of a
    /// parameter set supported by this module.
    pub fn from_pkey(pkey: PKey<T>) -> Result<SlhDsa<T>, ErrorStack> {
        let params = ParameterSet::ALL
            .iter()
            .find(|p| pkey.is_a(p.key_type()))
            .copied()
            .ok_or_else(|| ErrorStack::internal_error("not a supported SLH-DSA key"))?;
        Ok(SlhDsa::from_parts(params, pkey))
    }

    /// Returns the underlying [`PKey`].
    pub fn into_pkey(self) -> PKey<T> {
        self.pkey
    }
}

#[cfg(ossl350)]
impl<T> TryFrom<PKey<T>> for SlhDsa<T> {
    type Error = ErrorStack;

    fn try_from(pkey: PKey<T>) -> Result<SlhDsa<T>, ErrorStack> {
        SlhDsa::from_pkey(pkey)
    }
}

#[cfg(ossl350)]
impl<T> From<SlhDsa<T>> for PKey<T> {
    fn from(key: SlhDsa<T>) -> PKey<T> {
        key.into_pkey()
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

#[cfg(ossl350)]
mod ossl {
    use crate::error::ErrorStack;
    use crate::md_ctx::MdCtx;
    use crate::pkey::{HasPrivate, HasPublic, PKeyRef};
    use foreign_types::ForeignTypeRef;

    pub(super) fn sign<T: HasPrivate>(
        pkey: &PKeyRef<T>,
        message: &[u8],
        context: &[u8],
    ) -> Result<Vec<u8>, ErrorStack> {
        let mut md_ctx = MdCtx::new()?;
        let pkey_ctx = md_ctx.digest_sign_init(None, pkey)?;
        if !context.is_empty() {
            pkey_ctx.set_context_string(context)?;
        }
        let mut signature = vec![];
        md_ctx.digest_sign_to_vec(message, &mut signature)?;
        Ok(signature)
    }

    pub(super) fn verify<T: HasPublic>(
        pkey: &PKeyRef<T>,
        message: &[u8],
        context: &[u8],
        signature: &[u8],
    ) -> Result<bool, ErrorStack> {
        let mut md_ctx = MdCtx::new()?;
        let pkey_ctx = md_ctx.digest_verify_init(None, pkey)?;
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

#[cfg(boringssl)]
mod boring {
    use super::ParameterSet;
    use crate::error::ErrorStack;
    use libc::{c_int, c_void};

    /// The BoringSSL functions implementing a parameter set. BoringSSL
    /// exposes each parameter set as its own family of functions with
    /// identical signatures.
    pub(super) struct Functions {
        pub(super) generate_key: unsafe extern "C" fn(*mut u8, *mut u8),
        pub(super) public_from_private: unsafe extern "C" fn(*mut u8, *const u8),
        pub(super) sign:
            unsafe extern "C" fn(*mut u8, *const u8, *const u8, usize, *const u8, usize) -> c_int,
        pub(super) verify: unsafe extern "C" fn(
            *const u8,
            usize,
            *const u8,
            *const u8,
            usize,
            *const u8,
            usize,
        ) -> c_int,
    }

    /// Raw key material. `private` is empty for public keys and is
    /// cleansed on drop.
    #[derive(Clone)]
    pub(super) struct Key {
        pub(super) public: Vec<u8>,
        private: Vec<u8>,
    }

    impl Drop for Key {
        fn drop(&mut self) {
            unsafe {
                ffi::OPENSSL_cleanse(self.private.as_mut_ptr() as *mut c_void, self.private.len());
            }
        }
    }

    impl Key {
        pub(super) fn generate(params: ParameterSet) -> Key {
            let info = params.info();
            let mut public = vec![0; info.public_key_len];
            let mut private = vec![0; info.private_key_len];
            unsafe { (info.boring.generate_key)(public.as_mut_ptr(), private.as_mut_ptr()) };
            Key { public, private }
        }

        /// `bytes` must have the parameter set's private key length.
        pub(super) fn from_private(params: ParameterSet, bytes: &[u8]) -> Key {
            let info = params.info();
            debug_assert_eq!(bytes.len(), info.private_key_len);
            let mut public = vec![0; info.public_key_len];
            unsafe { (info.boring.public_from_private)(public.as_mut_ptr(), bytes.as_ptr()) };
            Key {
                public,
                private: bytes.to_vec(),
            }
        }

        /// `bytes` must have the parameter set's public key length.
        pub(super) fn from_public(bytes: &[u8]) -> Key {
            Key {
                public: bytes.to_vec(),
                private: vec![],
            }
        }

        pub(super) fn private(&self) -> &[u8] {
            &self.private
        }

        pub(super) fn sign(
            &self,
            params: ParameterSet,
            message: &[u8],
            context: &[u8],
        ) -> Result<Vec<u8>, ErrorStack> {
            let info = params.info();
            // Guaranteed by the `HasPrivate` bound on the caller.
            assert_eq!(self.private.len(), info.private_key_len);
            let mut signature = vec![0; info.signature_len];
            let r = unsafe {
                (info.boring.sign)(
                    signature.as_mut_ptr(),
                    self.private.as_ptr(),
                    message.as_ptr(),
                    message.len(),
                    context.as_ptr(),
                    context.len(),
                )
            };
            if r != 1 {
                return Err(ErrorStack::internal_error("SLH-DSA signing failed"));
            }
            Ok(signature)
        }

        pub(super) fn verify(
            &self,
            params: ParameterSet,
            message: &[u8],
            context: &[u8],
            signature: &[u8],
        ) -> bool {
            let info = params.info();
            unsafe {
                (info.boring.verify)(
                    signature.as_ptr(),
                    signature.len(),
                    self.public.as_ptr(),
                    message.as_ptr(),
                    message.len(),
                    context.as_ptr(),
                    context.len(),
                ) == 1
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // From BoringSSL's crypto/slhdsa/slhdsa_keygen.txt (NIST ACVP).
    const KAT_PRIV: &str = "2f896d61d9cd9038ca303394fadaa22a24ac5ec1d86a989ca2196c3c8632419c1a05a42fe300e87b16aee116cb2e236358e2c3e62632c9de03d08a535a0eb7e7";
    const KAT_PUB: &str = "1a05a42fe300e87b16aee116cb2e236358e2c3e62632c9de03d08a535a0eb7e7";
    const KAT_MSG: &[u8] = b"SLH-DSA test message";
    const KAT_CONTEXT: &[u8] = b"rust-openssl";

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
    fn known_answer() {
        let p = ParameterSet::SHA2_128S;
        let key = SlhDsa::private_key_from_raw_bytes(p, &hex::decode(KAT_PRIV).unwrap()).unwrap();
        assert_eq!(key.raw_public_key().unwrap(), hex::decode(KAT_PUB).unwrap());

        // A signature over KAT_MSG/KAT_CONTEXT produced by OpenSSL 3.5,
        // checked on every backend for interoperability.
        let sig = include_bytes!("../test/slh-dsa-sha2-128s.sig");
        let public = SlhDsa::public_key_from_raw_bytes(p, &hex::decode(KAT_PUB).unwrap()).unwrap();
        assert!(public.verify(KAT_MSG, KAT_CONTEXT, sig).unwrap());
        assert!(!public.verify(KAT_MSG, b"", sig).unwrap());
    }

    #[test]
    #[cfg(ossl350)]
    fn pkey_conversions() {
        let key = SlhDsa::generate(ParameterSet::SHA2_128S).unwrap();
        assert!(key.as_pkey().is_a(KeyType::SLH_DSA_SHA2_128S));

        let der = key.as_pkey().private_key_to_pkcs8().unwrap();
        let pkey = PKey::private_key_from_pkcs8(&der).unwrap();
        let key2 = SlhDsa::try_from(pkey).unwrap();
        assert_eq!(key2.parameter_set(), ParameterSet::SHA2_128S);
        assert_eq!(
            key2.raw_private_key().unwrap(),
            key.raw_private_key().unwrap()
        );

        let spki = key.as_pkey().public_key_to_der().unwrap();
        let public = SlhDsa::from_pkey(PKey::public_key_from_der(&spki).unwrap()).unwrap();
        let sig = key.sign(b"message", b"").unwrap();
        assert!(public.verify(b"message", b"", &sig).unwrap());

        let pkey: PKey<Private> = key.into();
        assert!(pkey.is_a(KeyType::SLH_DSA_SHA2_128S));

        let ed = PKey::generate_ed25519().unwrap();
        assert!(SlhDsa::from_pkey(ed).is_err());
    }
}
