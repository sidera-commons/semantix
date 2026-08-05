# Semantix Schema-Guided Semantic Frames v1

## Status

Proposed extension.

This document specifies a small, deterministic composition layer for turning
natural-language text into structured facts. It builds on semantic-module
retrieval and does not attempt unrestricted language understanding.

## Objective

Add a schema-guided frame parser above the existing Semantix runtime and
semantic-module APIs.

The parser accepts varied and imperfect English, retrieves a small set of
application-defined predicates, resolves typed arguments for each candidate,
and returns validated frames with confidence, provenance, and explicit
uncertainty.

The central design constraint is:

> Predicates and their argument schemas are closed and application-defined;
> the language used to express them is open-ended.

For example, these inputs may all produce the same predicate:

```text
Move my dentist appointment from Tuesday to Friday.
Can you reschedule the dentist for Friday instead?
Reshedule my dentst appt, Tues to Fri.
```

```json
{
  "predicate": "appointment.reschedule",
  "arguments": {
    "appointment_type": "dentist",
    "from_time": "2026-08-04",
    "to_time": "2026-08-07"
  }
}
```

The resulting frames are intended to be suitable inputs to a rule engine,
planner, dialogue manager, or other application-owned reasoner.

---

# Non-goals

Version 1 does not provide:

- General artificial intelligence or unrestricted English understanding
- Automatic invention of new predicates or argument schemas
- World knowledge
- Open-domain coreference resolution
- A complete syntactic, dependency, AMR, or semantic-role parse
- Automatic application actions or state mutation
- Authorization or policy decisions
- Hidden guessing when required information is absent
- Network access or an LLM dependency

Unknown, incomplete, and ambiguous inputs are normal parse outcomes rather
than runtime errors.

---

# Relationship to existing Semantix components

The frame parser composes existing components instead of changing their
responsibilities:

```text
input text
  │
  ├── normalization and spelling candidates
  │
  ├── semantic-module rank
  │     └── top predicate candidates
  │
  ├── application-registered slot resolvers
  │     └── typed argument candidates
  │
  ├── schema validation and candidate scoring
  │
  └── structured frames or explicit abstention
```

`semantix-core` remains a backend-neutral model runtime. `semantix-module`
continues to rank opaque item IDs. The application continues to own the
meaning of predicates, arguments, entities, and facts.

A frame schema binds an opaque semantic-module item ID to application-defined
argument requirements. Semantix may validate and apply that generic schema,
but it must not execute the predicate or interpret its domain meaning.

The proposed implementation belongs in an optional `semantix-frames` crate:

```text
semantix-frames
  ├── depends on semantix-core
  ├── depends on semantix-module
  ├── owns generic frame composition contracts
  └── contains no application-specific predicates or resolvers
```

No `semantix-core` API change is required for the initial implementation.

---

# Terminology

## Predicate

An opaque application-defined operation, event, state, or relation such as
`appointment.reschedule`. A predicate is identified by a semantic-module item
ID.

## Frame schema

The arguments, cardinalities, resolver names, and validation constraints
declared for one predicate.

## Slot

A named argument position in a frame schema, such as `from_time`, `person`, or
`quantity`.

## Resolver

A deterministic, application-registered component that finds and normalizes
candidate values for one slot type.

## Frame

One predicate plus resolved arguments, polarity, confidence, and provenance.

## Accepted fact

A frame that satisfied the configured acceptance threshold and all required
schema constraints. Whether an accepted fact is actionable remains an
application decision.

---

# Public data model

The exact module layout may change during implementation, but the serialized
contract should preserve the following information.

```rust
use std::collections::BTreeMap;

use semantix_module::ItemId;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSpan {
    pub byte_start: usize,
    pub byte_end: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CorrectionCandidate {
    pub span: TextSpan,
    pub original: String,
    pub replacement: String,
    pub confidence: f32,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedValue {
    pub value_type: String,
    pub raw: String,
    pub normalized: serde_json::Value,
    pub span: TextSpan,
    pub confidence: f32,
    pub resolver: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameArgument {
    pub role: String,
    pub values: Vec<ResolvedValue>,
    pub confidence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    Positive,
    Negative,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SemanticFrame {
    pub predicate: ItemId,
    pub arguments: BTreeMap<String, FrameArgument>,
    pub polarity: Polarity,
    pub score: f32,
    pub missing_required: Vec<String>,
    pub conflicts: Vec<FrameConflict>,
    pub evidence: FrameEvidence,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameConflict {
    pub kind: String,
    pub roles: Vec<String>,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameEvidence {
    pub route_score: f32,
    pub route_margin: Option<f32>,
    pub matched_spans: Vec<TextSpan>,
    pub corrected_spans: Vec<TextSpan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameParseCompletion {
    Complete,
    Partial,
    Ambiguous,
    Unsupported,
    AbstainedBelowThreshold,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameParseResult {
    pub original_text: String,
    pub normalized_text: String,
    pub corrections: Vec<CorrectionCandidate>,
    pub frames: Vec<SemanticFrame>,
    pub alternatives: Vec<SemanticFrame>,
    pub completion: FrameParseCompletion,
    pub trace: FrameParseTrace,
}
```

All `TextSpan` values use half-open UTF-8 byte ranges into `original_text`.
Ranges must fall on character boundaries. Normalized values must never replace
the original evidence.

`value_type`, role names, resolver names, conflict kinds, and predicate IDs are
opaque strings. This keeps the composition layer domain-neutral.

`ResolvedValue::normalized` is JSON-compatible so applications can represent
typed values without coupling Semantix to their domain types. Recommended
portable representations include:

| Value type | JSON representation |
|---|---|
| `text` | string |
| `boolean` | boolean |
| `integer` | number within the interoperable integer range |
| `decimal` | number or canonical decimal string |
| `date` | ISO 8601 date string |
| `time` | ISO 8601 time string |
| `datetime` | ISO 8601 datetime string with offset when known |
| `duration` | ISO 8601 duration string |
| `quantity` | object containing `value` and `unit` |
| `identifier` | string |
| application-defined | application-defined JSON value |

Parsing a relative time such as `tomorrow` requires an explicit reference time
and timezone in the request. A parser must not silently use machine-local time.

---

# Frame schemas

Schemas are application-owned data supplied to the parser. They may be
registered programmatically or loaded from a companion `frames.toml` file.

```rust
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameSchema {
    pub predicate: ItemId,
    pub slots: Vec<SlotSchema>,
    pub constraints: Vec<FrameConstraint>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlotSchema {
    pub name: String,
    pub resolver: String,
    pub value_type: String,
    pub required: bool,
    pub cardinality: SlotCardinality,
    pub hints: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SlotCardinality {
    ZeroOrOne,
    ExactlyOne,
    ZeroOrMore,
    OneOrMore,
}
```

Example `frames.toml`:

```toml
format_version = 1
module_id = "example.appointments"
module_version = "1.0.0"
collection = "appointment-actions"

[parsing]
candidate_limit = 3
alternative_limit = 2
minimum_frame_score = 0.65
minimum_frame_margin = 0.08
maximum_correction_variants = 2

[[schemas]]
predicate = "appointment.reschedule"

[[schemas.slots]]
name = "appointment_type"
resolver = "appointment-kind"
value_type = "appointment-kind"
required = false
cardinality = "zero-or-one"
hints = ["appointment", "booking", "visit"]

[[schemas.slots]]
name = "from_time"
resolver = "datetime"
value_type = "datetime"
required = true
cardinality = "exactly-one"
hints = ["from", "currently", "originally"]

[[schemas.slots]]
name = "to_time"
resolver = "datetime"
value_type = "datetime"
required = true
cardinality = "exactly-one"
hints = ["to", "until", "instead", "new time"]

[[schemas.constraints]]
kind = "not-equal"
roles = ["from_time", "to_time"]
```

The schema predicate must identify an item in the configured collection.
Duplicate predicates, duplicate slot names, unknown resolver names, impossible
cardinalities, and constraints referencing unknown roles must be rejected at
load time.

Schema definitions should not be embedded into compiled semantic-module
artifacts in version 1. Keeping them separate allows reasoning contracts to
evolve without recompiling embeddings. An item may carry an opaque metadata
reference to a schema for application convenience.

---

# Parser request

```rust
pub struct FrameParseRequest<'a> {
    pub text: &'a str,
    pub collection: &'a CollectionId,
    pub reference_time: Option<chrono::DateTime<chrono::FixedOffset>>,
    pub locale: Option<&'a str>,
    pub limit: Option<usize>,
}
```

The concrete time type is illustrative. The implementation may use an
application-neutral timestamp wrapper to avoid requiring a particular date
library in the public API.

The parser must reject an empty input and inputs exceeding configured resource
limits. Missing contextual values, such as a reference time needed by a slot
resolver, produce unresolved arguments rather than fabricated values.

---

# Resolver contract

Slot resolution is extensible and deterministic:

```rust
pub trait SlotResolver: Send + Sync {
    fn name(&self) -> &str;

    fn resolve(
        &self,
        context: &ResolutionContext<'_>,
        slot: &SlotSchema,
    ) -> Result<Vec<ResolvedValue>, FrameError>;
}

pub struct ResolutionContext<'a> {
    pub original_text: &'a str,
    pub normalized_text: &'a str,
    pub normalization_map: &'a NormalizationMap,
    pub corrections: &'a [CorrectionCandidate],
    pub occupied_spans: &'a [TextSpan],
    pub reference_time: Option<&'a ReferenceTime>,
    pub locale: Option<&'a str>,
    pub hints: &'a [String],
}
```

Resolvers return candidates, not final decisions. The frame composer selects a
non-conflicting assignment that maximizes schema fit.

Recommended reusable resolvers are:

- Exact and fuzzy application lexicons
- Enumerated values and aliases
- Integers and decimals
- Quantities and units
- Absolute and relative dates and times
- Durations
- Email addresses, URLs, and application identifiers
- Quoted text
- Bounded free-text spans

Application-specific entity lookups, such as contacts or catalog products,
must be registered by the application. The frame parser must not access
application storage itself.

Resolver outputs must be stable for the same explicit inputs. A resolver using
mutable application data is responsible for providing its own snapshot or
version identity in the trace.

---

# Normalization and spelling tolerance

Normalization exists to improve matching while retaining auditable source
text.

The default normalizer should perform only transformations that preserve
meaning:

- Unicode normalization
- Canonical whitespace
- Canonical apostrophes and quotation marks
- Optional case folding for lookup
- Optional punctuation normalization

Every normalization must maintain a mapping back to byte spans in the original
text.

Spelling correction is candidate generation, not destructive preprocessing.
A correction provider may use:

- Edit distance
- A SymSpell- or BK-tree-style dictionary
- Character n-gram similarity
- Application lexicons
- Known schema vocabulary and aliases

The parser should evaluate the original text and at most a configured number
of high-confidence corrected variants. It must:

- Preserve every original token and span
- Record every applied correction and its provider
- Prefer the original interpretation when scores are effectively equal
- Avoid correcting identifier-shaped tokens by default
- Avoid correcting probable proper names unless an application lexicon matches
- Bound the number of corrections and interpretation variants
- Permit correction to improve routing and resolution without modifying the
  returned `original_text`

Misspellings must also be represented in evaluation data. Correctly spelled
examples alone are insufficient evidence of robustness.

---

# Candidate generation

The parser requests more than one result from `semantix-module` so argument
constraints can distinguish semantically adjacent predicates.

For every input variant:

1. Rank the configured semantic collection.
2. Retain up to `candidate_limit` predicate candidates.
3. Discard predicates without a registered frame schema.
4. Resolve the declared slots for each remaining schema.
5. Construct one or more non-conflicting argument assignments.
6. Validate schema constraints.
7. Score and sort the resulting frames.

The routing result is evidence, not the final parse. A lower-ranked predicate
may win if its required arguments are present and the higher-ranked predicate
cannot form a valid frame.

An implementation may add a character n-gram or keyword score to candidate
generation. Lexical scores must supplement, not replace, semantic-module
ranking.

---

# Argument assignment

Argument assignment should remain deliberately small in version 1. It is a
bounded search over resolver candidates, not a general language parser.

The composer must consider:

- Slot cardinality
- Overlapping evidence spans
- Slot hints near candidate spans
- Resolver confidence
- Required-slot coverage
- Type compatibility
- Declared cross-slot constraints

By default, one source span should not satisfy two different roles in the same
frame. A schema or resolver may explicitly opt into shared spans when this is
meaningful.

The search must be bounded by configuration. Implementations may use a small
beam search, but deterministic tie-breaking is required:

1. Higher frame score
2. Fewer missing required arguments
3. Fewer conflicts
4. Fewer spelling corrections
5. Higher semantic route score
6. Lexicographically smaller predicate ID
7. Lexicographic serialized argument order

---

# Frame scoring

All score components must be finite and normalized before combination.

The default scoring model is conceptually:

```text
frame score =
    route contribution
  + required-slot coverage contribution
  + optional-slot coverage contribution
  + resolver-confidence contribution
  + type-compatibility contribution
  + lexical-support contribution
  - missing-required penalty
  - constraint-conflict penalty
  - correction penalty
```

The implementation must expose component scores in its trace. Weights are
configuration, not universal constants, and should be calibrated against the
module's evaluation cases.

Frame scores must not be described as probabilities unless a separate
calibration procedure demonstrates that interpretation.

Acceptance requires all of the following:

- The best frame satisfies `minimum_frame_score`.
- Its margin over the second meaningfully different frame satisfies
  `minimum_frame_margin` when an alternative exists.
- It has no fatal schema conflict.
- Completion rules permit its set of missing arguments.

A complete frame has every required argument and no fatal conflict. A partial
frame may be returned for dialogue or follow-up reasoning, but it must not be
silently promoted to complete.

---

# Completion semantics

`FrameParseCompletion` has the following meanings:

| Completion | Meaning |
|---|---|
| `complete` | At least one accepted frame has all required arguments. |
| `partial` | A predicate is supported, but required information is missing. |
| `ambiguous` | Multiple materially different frames remain within the configured margin. |
| `unsupported` | No routed predicate has a registered schema or usable evidence. |
| `abstained_below_threshold` | Candidates exist, but none meets the acceptance threshold. |

Runtime failures, corrupt artifacts, and invalid configuration remain errors.
Normal uncertainty must be represented by a completion value.

When completion is `ambiguous`, `frames` contains no implicitly selected
winner and `alternatives` contains the competing interpretations. When
completion is `partial`, `frames` may contain the best partial interpretation
with `missing_required` populated.

---

# Multiple facts and relations

The serialized result supports multiple frames, but version 1 should optimize
for one principal frame per input or independently joined clause.

Simple clause splitting may recognize explicit conjunctions and punctuation:

```text
Cancel the dentist appointment and remind me to call Sarah.
```

This may produce two independent frames. The parser must not infer an ordering
or dependency unless the input contains explicit evidence.

Version 1 may preserve conditions, causes, and references as unresolved typed
text arguments. A later version may add a domain-neutral relationship model
with a deliberately small vocabulary:

- condition
- temporal order
- cause
- conjunction
- disjunction
- reference

Unsupported relationships must remain source text rather than being dropped
or invented.

---

# Reasoning contract

The parser produces evidence-bearing candidate facts. It does not reason over
them or execute them.

Applications consuming frames should follow these rules:

- Only `complete` frames are eligible for automatic action by default.
- `partial` frames may be used to request missing information.
- `ambiguous` frames require disambiguation or application policy.
- Original spans remain the authority for explaining an extraction.
- Normalized values are conveniences for computation, not replacements for
  evidence.
- Predicate confidence does not authorize an operation.
- Parser acceptance does not imply policy approval.

A reasoner should consume a stable fact projection rather than the entire
parser trace:

```rust
pub struct ReasoningFact {
    pub id: String,
    pub predicate: ItemId,
    pub arguments: BTreeMap<String, serde_json::Value>,
    pub polarity: Polarity,
    pub source_frame: usize,
}
```

Projection is application-owned because the application decides whether a
frame is sufficiently complete and trustworthy for its reasoning rules.

---

# Parser API

An illustrative composition API is:

```rust
let parser = FrameParser::builder(loaded_semantic_module, runtime_registry)
    .schemas(frame_schema_registry)
    .register_resolver("datetime", datetime_resolver)
    .register_resolver("appointment-kind", appointment_kind_resolver)
    .normalizer(default_normalizer)
    .correction_provider(domain_spelling_provider)
    .build()?;

let result = parser.parse(FrameParseRequest {
    text: "Reshedule my dentst appt from Tues to Fri",
    collection: &CollectionId::from("appointment-actions"),
    reference_time: Some(reference_time),
    locale: Some("en-US"),
    limit: None,
})?;
```

Builder validation must fail before parsing when:

- A schema references an unknown predicate.
- A schema references an unregistered resolver.
- Schema configuration is internally inconsistent.
- Limits or thresholds are invalid.
- The loaded semantic module and schema declaration identify different module
  versions when strict compatibility is enabled.

The result should provide a conversion to `SemanticValue::Record` for callers
that need the generic runtime value, but the typed `FrameParseResult` remains
the preferred Rust API.

---

# Trace and provenance

`FrameParseTrace` should include at least:

- Semantic module ID and version
- Embedding runtime and model fingerprint
- Frame-schema source identity or hash
- Registered resolver identities or versions
- Normalizer and correction-provider identities
- Number of evaluated text variants
- Ranked predicate candidates and their scores
- Per-frame score components
- Applied thresholds
- Candidate and search limits
- Per-stage timings

Traces must not include secret application data by default. Applications are
responsible for redacting sensitive extracted values before logging serialized
parse results.

Given identical artifacts, configuration, resolver snapshots, explicit
context, and input text, parsing and serialized output must be deterministic.

---

# Evaluation format

Frame modules should carry regression cases separate from semantic retrieval
cases. An illustrative `frame-evaluations.toml` format is:

```toml
[[cases]]
id = "reschedule-misspelled"
collection = "appointment-actions"
input = "Reshedule my dentst appt from Tues to Fri"
reference_time = "2026-08-03T12:00:00-07:00"
expected_completion = "complete"
expected_predicates = ["appointment.reschedule"]

[[cases.expected_arguments]]
predicate = "appointment.reschedule"
role = "appointment_type"
value_type = "appointment-kind"
normalized = "dentist"

[[cases.expected_arguments]]
predicate = "appointment.reschedule"
role = "from_time"
value_type = "datetime"
normalized = "2026-08-04"

[[cases.expected_arguments]]
predicate = "appointment.reschedule"
role = "to_time"
value_type = "datetime"
normalized = "2026-08-07"
```

Evaluation should report:

- Predicate top-1 accuracy
- Predicate recall within the routing candidate limit
- Slot precision, recall, and F1
- Normalized-value exact match
- Complete-frame exact match
- Completion classification accuracy
- Ambiguity and abstention quality
- False acceptance rate for unsupported inputs
- Accuracy degradation on misspelled and noisy variants

Test sets must include:

- Paraphrases absent from semantic-module examples
- Common deletions, insertions, substitutions, and transpositions
- Unknown names and identifiers that must not be corrected
- Negated inputs
- Missing required arguments
- Conflicting arguments
- Inputs close to two predicates
- Unsupported topics
- Multiple explicit clauses
- Relative times with and without reference context

Thresholds and scoring weights should be changed only with an accompanying
evaluation report.

---

# Resource and safety limits

The parser must expose finite limits for:

- Input byte length
- Predicate candidates
- Correction candidates per token
- Corrected input variants
- Resolver candidates per slot
- Argument assignments per frame
- Returned frames and alternatives
- Clause count

The default implementation must perform no network access. Resolver and
correction-provider implementations must be explicitly registered, so
applications can audit any implementation with external behavior.

Free-text resolvers must not consume the entire input merely to satisfy a
required slot when no positive boundary evidence exists. A low-confidence
unresolved slot is preferable to fabricated structure.

---

# Implementation phases

## Phase 1: deterministic frame composition

- Add `semantix-frames`.
- Add typed schemas and parse results.
- Retrieve the top predicate candidates through `semantix-module`.
- Add exact/fuzzy lexicon, enum, numeric, datetime, and bounded-text resolver
  contracts.
- Add required-slot validation, scoring, ambiguity, and abstention.
- Add frame evaluation cases and metrics.

Phase 1 requires no new machine-learning model.

## Phase 2: spelling robustness

- Add normalization-to-original span mapping.
- Add bounded correction candidate providers.
- Score original and corrected interpretations.
- Add systematic noisy-input evaluation.

## Phase 3: optional token model

- Allow a compact ONNX token-classification model to provide additional
  resolver candidates.
- Preserve token-to-original-text offsets.
- Combine model scores with deterministic resolver and schema evidence.

The token model is an enhancement, not a required dependency or sole source of
truth.

## Phase 4: optional clause and relation support

- Split explicit coordinated clauses.
- Return multiple frames.
- Preserve or type explicit conditions and temporal relationships.
- Add relationship-focused evaluation cases.

---

# Acceptance criteria

The version 1 implementation is complete when:

1. An application can register schemas for semantic-module item IDs without
   changing `semantix-core`.
2. The parser ranks multiple predicates and may select a lower-ranked predicate
   when its schema fit is better.
3. Registered resolvers return typed values with original byte spans.
4. Required slots, cardinalities, and declared constraints affect completion.
5. Complete, partial, ambiguous, unsupported, and threshold abstention outcomes
   are distinct.
6. Misspelling corrections are bounded, optional, recorded, and never destroy
   original evidence.
7. The same explicit inputs and component versions produce byte-stable JSON.
8. Evaluation covers predicates, slots, normalized values, abstention, and
   noisy text.
9. No parser result causes application execution or policy decisions inside
   Semantix.
10. A reasoner can project complete frames into predicate-and-argument facts
    without inspecting model tensors or ranking internals.

---

# Design summary

Schema-guided frames deliberately trade unrestricted interpretation for
predictable structure:

```text
known predicates + open wording + typed resolvers + explicit uncertainty
```

This is sufficient for useful symbolic reasoning over application domains,
remains compatible with the existing offline Semantix architecture, and leaves
a clear path for small optional models where deterministic extraction is not
enough.
