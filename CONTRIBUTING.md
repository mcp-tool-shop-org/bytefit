# Contributing to bytefit

Thank you for contributing to `@mcptoolshop/bytefit`!

## Development Setup

1. Clone the repository and install dependencies using the committed lockfile (Node >= 20 required):

   ```bash
   npm ci
   ```

2. Run the verification suite (TypeScript typecheck, ESLint zero-warning check, build, unit tests, and `fast-check` property-based fuzz tests):

   ```bash
   npm run typecheck
   npm run lint
   npm run build
   npm test
   ```

   Or run the combined verification gate:

   ```bash
   npm run verify
   ```

3. Verify dependencies and architecture boundaries:

   ```bash
   npm audit --audit-level=moderate
   npx --yes @dogfood-lab/atlas@1.28.0 check
   ```

## Pull Request Guidelines

- Keep changes focused and ensure `npm run verify` passes with zero TypeScript or ESLint warnings.
- Add or update unit and property-based fuzz tests in `src/tests/` for any new or modified behavior.
- If you add, remove, or reorganize modules across repository boundaries, update `atlas/boundaries.yaml` if needed and regenerate `atlas/` via `npx --yes @dogfood-lab/atlas@1.28.0 map`.
- Never commit secrets, tokens, credentials, local machine paths, or personal information.
- Do not open security vulnerability reports as public issues; see [SECURITY.md](SECURITY.md) for private reporting.
