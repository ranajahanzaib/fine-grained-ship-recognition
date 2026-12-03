# Contributing

Contributions to the SAR Vessel Intelligence research platform are welcome. Issues and pull requests should describe the user-visible change, the research or data assumptions it relies on, and how the change was verified.

## Development setup

Use Node.js 22, pnpm 10, Python 3.11 or later with uv, and a stable Rust toolchain.

```sh
git clone https://github.com/ranajahanzaib/fine-grained-ship-recognition.git
cd fine-grained-ship-recognition
make setup
```

Run the local checks before opening a pull request:

```sh
make test
make lint
make build
make test-e2e-install
make test-e2e
```

The Python tests use small deterministic fixtures. They validate software behavior and are not scientific observations. The Playwright suite builds and serves an isolated production bundle and verifies research routes with an empty local-data root; it does not create scientific observations. Changes to analysis code should preserve sample, split, checkpoint, and dataset provenance, and must not tune on held-out test data.

## Data and privacy

Do not commit FUSAR-Ship imagery, AIS identifiers, derived data that cannot be redistributed, model weights, local reports, or credentials. The dataset's source terms apply independently of this repository's MIT license. For bug reports, include a minimal reproducible example and sanitized logs; do not attach source chips or private dataset metadata to public issues.

## Pull requests

- Keep each change focused and explain its motivation.
- Add or update tests for behavior changes.
- Update user documentation when commands, outputs, or limitations change.
- Call out data, evaluation, compatibility, or security implications.
- Use clear commit and pull request titles.

For security vulnerabilities, follow [the security policy](.github/SECURITY.md). For community conduct, see the [Code of Conduct](CODE_OF_CONDUCT.md).
