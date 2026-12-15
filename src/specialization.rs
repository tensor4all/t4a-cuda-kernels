//! Compiled-parameter classification and the artifact keys of prepared entries.
//!
//! The crate's kernels are compiled as whole translation units, and one exported
//! symbol serves every runtime tag it dispatches. The classification therefore has
//! two levels, and this module is their single owner:
//!
//! - [`module_artifact_key`] identifies the **compilation artifact**: the ABI
//!   revision, the module name, the composed source (header + translation unit) and
//!   the caller's compiler options, target and compiler version. Every compiled
//!   parameter is in the source the compiler sees; no runtime tag, extent, stride,
//!   offset, length, start, padding/window amount or numerical scalar enters it.
//! - [`prepared_entry_key`] identifies a **prepared entry**: the module artifact plus
//!   the symbol a launch calls ([`symbol`]). Fast and general rank symbols are
//!   compiled from the same translation unit, so a consumer compiles the module once
//!   and keys its prepared bindings by the symbol.
//!
//! Both keys compose the module source, so they belong to prepare: build them once
//! when an artifact is prepared, never on the warm execution path.
//!
//! The parameter classes behind this split, with the source evidence, are in
//! `docs/design/slice-compiled-parameters.md` §1 and the ABI document's
//! "Specialization record". The fusion emitter is the other compiled path: its
//! dtype, op set, arity and output count are part of the generated source and so of
//! [`crate::fusion::artifact_key`]; its element count is runtime.

use crate::fusion::{push_field, push_text, ArtifactKey};
use crate::source;
use crate::{Entry, RankVariant, ABI_REVISION};

/// The exported symbol a prepared plan of `entry` at `rank` launches.
///
/// [`RankVariant::Fast`] is [`Entry::name`]. [`RankVariant::General`] is the `_any`
/// twin from [`Entry::general`]; an entry without a general twin (a flat entry,
/// `tiled_transpose`, or `tiled_unary`/`tiled_binary`) has none, and a `plan_*`
/// launch never asks for that pair.
pub fn symbol(entry: Entry, rank: RankVariant) -> Option<&'static str> {
    match rank {
        RankVariant::Fast => Some(entry.name()),
        RankVariant::General => entry.general().map(|general| general.name()),
    }
}

/// Compilation artifact key of one source module.
///
/// The material is the ABI revision, the module name, the composed module source
/// ([`source::compose`], so the shared header is included), the compiler options, the
/// target (architecture and output kind) and the compiler version, each
/// length-prefixed. Nothing shape-, stride-, offset- or scalar-valued has a place in
/// it. This composes the source, so call it during prepare, not per launch.
pub fn module_artifact_key(
    module: &source::Module,
    options: &str,
    target: &str,
    compiler: &str,
) -> ArtifactKey {
    let mut material = Vec::new();
    push_field(&mut material, &ABI_REVISION.to_le_bytes());
    push_text(&mut material, module.name);
    push_text(&mut material, &source::compose(module));
    push_text(&mut material, options);
    push_text(&mut material, target);
    push_text(&mut material, compiler);
    ArtifactKey::from_material(material)
}

/// Identity of one prepared static entry: its module's compilation artifact and the
/// symbol a launch calls.
///
/// Two entries of one module, or the fast and general variants of one entry, share
/// [`PreparedEntryKey::artifact`] and differ in [`PreparedEntryKey::symbol`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PreparedEntryKey {
    artifact: ArtifactKey,
    symbol: &'static str,
}

impl PreparedEntryKey {
    /// The compilation artifact of the entry's module, for the module cache.
    pub fn artifact(&self) -> &ArtifactKey {
        &self.artifact
    }

    /// The exported symbol a launch of this prepared entry calls.
    pub fn symbol(&self) -> &'static str {
        self.symbol
    }
}

/// Prepared-plan key of `entry` at `rank`: the module artifact plus the symbol.
///
/// Build it during prepare; it composes the module source.
/// `None` when the entry has no module or no symbol for `rank`; neither happens for
/// a `plan_*` launch, and [`crate::Entry::ALL`] entries all resolve to a module.
pub fn prepared_entry_key(
    entry: Entry,
    rank: RankVariant,
    options: &str,
    target: &str,
    compiler: &str,
) -> Option<PreparedEntryKey> {
    let module = source::module_of(entry)?;
    let symbol = symbol(entry, rank)?;
    Some(PreparedEntryKey {
        artifact: module_artifact_key(module, options, target, compiler),
        symbol,
    })
}
