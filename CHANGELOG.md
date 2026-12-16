# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

### Added

- Generation spans record prompt cache counts as `gen_ai.usage.cache_read.input_tokens` and `gen_ai.usage.cache_creation.input_tokens`. They are set only when the SDK reports them: cache reads from openai-agents 0.8.0, cache writes from 0.18.1
- `ProcessorConfig.datadog_llmobs_enabled` sets `dd_llmobs_enabled` on workflow root spans to opt in or out of Datadog LLM Observability conversion (see Datadog's [OpenTelemetry instrumentation](https://docs.datadoghq.com/llm_observability/instrument/otel_instrumentation/#enabling-llm-observability-conversion) docs). Does not affect APM sampling or retention
- Initial release of `openai-agents-opentelemetry`
- `OpenTelemetryTracingProcessor` class that bridges OpenAI Agents SDK traces to OpenTelemetry
- Support for all SDK span types:
  - Agent spans with name, tools, and handoffs attributes
  - Generation spans with model and usage metrics
  - Function/tool spans with input and output
  - Handoff spans with source and target agent
  - Guardrail spans with triggered status
  - Response, transcription, speech, and MCP tools spans
- Thread-safe span context management for parallel operations
- Explicit parent context propagation (avoids global context issues with overlapping spans)
- Comprehensive error handling and serialization
- 90%+ test coverage
- CI/CD with GitHub Actions:
  - Multi-Python version testing (3.9, 3.11, 3.13)
  - Weekly SDK compatibility checks
  - Automated PyPI publishing on release
- Pre-commit hooks for code quality enforcement
- Conventional commit message enforcement

[Unreleased]: https://github.com/damianoneill/openai-agents-opentelemetry/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/damianoneill/openai-agents-opentelemetry/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/damianoneill/openai-agents-opentelemetry/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/damianoneill/openai-agents-opentelemetry/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/damianoneill/openai-agents-opentelemetry/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/damianoneill/openai-agents-opentelemetry/releases/tag/v0.1.0

## v0.6.0 (2026-12-16)

### Feat

- record prompt cache read and write tokens on generation spans (#6)

## v0.5.0 (2026-11-06)

### Feat

- add datadog_llmobs_enabled to ProcessorConfig

## v0.4.1 (2026-10-01)

### Fix

- add py.typed marker so downstream projects get the types

## v0.4.0 (2026-06-16)

### Feat

- capture late-written custom span data and emit list values as OTel sequence attributes

## v0.3.0 (2026-06-03)

### Feat

- added test for missing baggage value
- stamp baggage attributes on workflow root spans

## v0.2.2 (2026-04-07)

### Fix

- remove unreachable is_recording() guards
- guard span attribute writes with is_recording()

## v0.2.1 (2026-01-31)

### Fix

- handle dict/list tool inputs, extract error types correctly, and emit duration metrics
- prevent memory leak when span creation partially fails
- add create_metrics_views() helper to apply OTel GenAI recommended histogram bucket boundaries

## v0.2.0 (2026-01-31)

### BREAKING CHANGE

- Span names and attribute names changed to follow
  OpenTelemetry Semantic Conventions for GenAI.

### Feat

- add baggage support for context propagation (Phase 5)
- add metrics support for token usage and agent operations (Phase 4)
- add configurable content capture and span events (Phase 3)
- align with OTel GenAI semantic conventions (Phase 2)
- add instrumentation scope versioning (Phase 1)

## v0.1.1 (2026-01-29)

### Fix

- remove email from package metadata

## v0.1.0 (2026-01-29)

### Feat

- initial release of openai-agents-opentelemetry
