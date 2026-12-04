# Tests

- `unit/`: deterministic tests without network access.
- `integration/`: cross-module or data-contract tests.

Tests must not access live external sites. Network acquisition runs only through
explicit operator commands under `scripts/collection/`.
