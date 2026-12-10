# Versioning Policy

AILEE Trust Layer follows a **strict, trust-preserving versioning policy** designed to ensure stability, predictability, and long-term usability in production systems.

This project treats version numbers as **contracts**, not marketing signals.

---

## Version Format

Versions follow semantic versioning:

```
MAJOR.MINOR.PATCH
```

Example: `9.1.1`

---

## Major Versions (X.0.0)

A major version change indicates **breaking changes**.

This includes:
- Changes to core trust semantics
- Removal or renaming of public APIs
- Alteration of safety, grace, consensus, or fallback behavior
- Changes that invalidate prior audit assumptions
- Modifications to the AILEE equation or decision pipeline

**Breaking changes will only occur in a new major version.**

**Migration guides will be provided for all major version upgrades.**

The v11.0.0 research preview marks the new experimental wallet execution boundary and its state/IPC format changes, not an intentional change to the core trust pipeline semantics. See the [changelog](../CHANGELOG.md) for upgrade guidance. Experimental Domain C state requires fresh explicit research enrollment; existing state and protocol versions are not relabeled or silently migrated. The release's research scope does not imply production security assurance.

---

## Minor Versions (X.Y.0)

Minor versions introduce **additive, backward-compatible improvements**.

This may include:
- New optional modules (monitoring, serialization, replay)
- New configuration presets for additional domains
- Additional peer adapters
- Enhanced observability features
- New utility functions and convenience helpers
- Expanded documentation and examples

Minor releases will **never alter existing behavior**.

Compatibility commitments apply within a supported major release; consult the
changelog for the scope of each release.

---

## Patch Versions (X.Y.Z)

Patch versions are reserved for:
- Bug fixes that restore intended behavior
- Documentation corrections and clarifications
- Performance optimizations with identical outputs
- Internal refactoring with no behavioral change
- Security patches

Patch releases will **not change governing decision semantics for identical
inputs, configuration, and relevant state**. Non-semantic operational metadata
may still vary unless supplied or controlled by the caller.

The v10.0.2 fallback correction is a patch because finite trusted output and
authoritative hard bounds were already required contracts. Disjoint fallback
and hard-bound policies are rejected explicitly, while legitimate fallback
policies and ordinary calculations retain their behavior. Stable arithmetic
corrects overflow cases; invalid output or derived numeric audit evidence fails
before state commit. This does not change safety/GRACE/consensus routing,
intentional `SKIPPED` acceptance, or governed fallback-history updates. See the
[v10.0.2 evidence](FALLBACK_INTEGRITY_V10_0_2.md).

---

## Stability Guarantees (Supported Major Releases)

Within a supported major series, AILEE Trust Layer guarantees:

✅ **Stable public APIs** — No function signature changes  
✅ **Stable trust semantics** — Identical inputs = identical trust decisions  
✅ **Deterministic behavior** — No randomness introduced  
✅ **No silent changes** — All changes documented in changelog  
✅ **No forced migrations** — Upgrades are opt-in and safe  

Users can upgrade within a supported major series with confidence, subject to
documented deprecations and release notes.

---

## Experimental Features

Any experimental or non-stable features will be:
- Clearly labeled with `EXPERIMENTAL` in docstrings
- Opt-in only (never imported by default)
- Isolated from the core trust pipeline
- Documented with stability warnings

Experimental features will **never** affect default behavior or core pipeline.

---

## Deprecation Policy

When features must be deprecated:

1. **Announce** in release notes with migration path
2. **Deprecate** in MINOR version with runtime warnings
3. **Remove** only in next MAJOR version (minimum 6 months later)

**No features will be removed without clear advance notice.**

---

## Trust Commitment

AILEE Trust Layer prioritizes **predictability over velocity**.

- Changes are made deliberately
- Stability is preserved intentionally
- Trust is built by honoring contracts over time
- Production systems deserve stable foundations

---

## Version History & Changelog

### v4.7.0 (December 17, 2025) — Historical Release

**Type:** Minor (Additive Changes)

**New Features:**
- ✅ 17 domain-optimized configuration presets
- ✅ 6 advanced peer adapters for multi-model systems
- ✅ Enterprise monitoring with AlertingMonitor and PrometheusExporter
- ✅ Comprehensive serialization (audit logs, CSV, compact formats)
- ✅ Deterministic replay and regression testing utilities
- ✅ Enhanced package initialization with `create_pipeline()` convenience function

**Improvements:**
- Enhanced TrustMonitor with 10+ new metrics
- Added MetricSnapshot for point-in-time captures
- Improved documentation across all modules
- Added performance benchmarks

**Breaking Changes:** None

**Migration Required:** No

**Backward Compatibility:** Preserved for the documented public interfaces

---

### Initial Stable Release

**Type:** Major (Initial Stable Release)

**Core Features:**
- ✅ Multi-layered trust pipeline (Safety, Grace, Consensus, Fallback)
- ✅ Deterministic decision-making with full auditability
- ✅ GRACE Layer for borderline mediation
- ✅ Peer-based consensus without centralization
- ✅ Stability-preserving fallback mechanisms
- ✅ Complete audit schema and traceability
- ✅ 3 initial configuration presets (LLM, Sensor, Financial)
- ✅ Basic peer adapters (Static, Rolling)
- ✅ Core monitoring (TrustMonitor)
- ✅ Basic serialization (dict, JSON)

**Philosophy Established:**
- Trust is structure, not probability
- Decisions are earned, not assumed
- Explainability is mandatory
- Safety over convenience

---

## Upcoming Releases

### Future Releases (Unscheduled)

**Tentative Features:**
- Streaming support for real-time pipelines
- Async adapters for high-throughput systems
- Time-series specific Grace policies
- Extended consensus protocols (Byzantine fault tolerance)
- Additional domain presets based on community feedback

**Status:** Under consideration  
**Timeline:** TBD based on production feedback

**The core architecture will remain stable.**

---

## Release Cycle

AILEE Trust Layer does not follow a fixed release schedule.

**Releases occur when:**
1. Sufficient value has been added (minor)
2. Critical bugs are fixed (patch)
3. Breaking changes are necessary (major, with extensive notice)

**Quality over cadence.**

---

## Security Updates

Security patches will be:
- Released immediately as PATCH versions
- Backported to all supported MAJOR versions
- Announced via GitHub Security Advisories
- Documented with CVE numbers when applicable

**Current security support:** refer to the latest release notes and GitHub
Security Advisories for supported release lines. This document does not assign
support windows that are not otherwise published by the project.

---

## Version Support Policy

| Version | Status | Support End Date |
|---------|--------|------------------|
| v11.x | **Current release line (research preview)** | Not published |
| v10.x | Previous major line | Not published |
| v9.x | Previous major line | Not published |
| Earlier releases | See release notes | Not published |

---

## Community Contributions

Community contributions follow the same versioning rules:
- New features → Minor release
- Bug fixes → Patch release
- Breaking changes → Require maintainer approval and major version planning

All contributions must maintain backward compatibility within the current major
release unless a breaking release is explicitly planned.

---

## Version Verification

Check your installed version:

```python
import ailee
print(ailee.__version__)  # "11.0.0"
print(ailee.get_info())   # Full package info
```

Or via command line:

```bash
pip show ailee-trust-layer
```

---

## Summary

- **v11.x is the current major release line (research preview)**
- **Breaking changes require a new major version**
- **Additive improvements** remain backward-compatible
- **Documentation and clarity** are first-class concerns
- **Security patches** are prioritized and immediate

**Versioning exists to protect users — not to signal activity.**

---

## Questions?

For version-specific questions or concerns:
- Open a [GitHub Discussion](https://github.com/dfeen87/ailee-trust-layer/discussions)
- Check [Release Notes](https://github.com/dfeen87/ailee-trust-layer/releases)
- Review migration guidance in the release notes when applicable

---

**AILEE Trust Layer**  
*Trust is a contract, not a promise.*

Last Updated: December 9, 2026
