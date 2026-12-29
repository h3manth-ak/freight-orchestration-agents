# Development process

1. **Plan:** each piece of work has an issue with acceptance criteria.
2. **Branch:** `feat/…`, `fix/…` or `docs/…` from `main`.
3. **Commit:** small, single-purpose, in Conventional Commits form.
4. **Pull request:** links its issue and states how it was verified.
5. **Review:** findings are recorded on the pull request and resolved before merge.
6. **Merge:** tests pass and the definition of done is met.

## Definition of done
- Acceptance criteria met, with tests for new behaviour.
- `pytest -q` passes (from the first code change onward).
- Documentation updated where behaviour or design changed.
- No secrets or generated files committed.
