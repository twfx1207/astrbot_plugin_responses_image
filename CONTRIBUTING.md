# Development

This is a standalone AstrBot plugin repository. AstrBot is a host dependency, not vendored source. Runtime configuration and user data belong in AstrBot's data directory and must not be committed here.

## Modules

| File | Responsibility |
| --- | --- |
| `main.py` | Lifecycle, public tools and commands, queue admission and permissions. |
| `request_context.py` | Request-local tools, reference candidates and completion receipt validation. |
| `generation.py` | Reference collection, drawing workflow and returning pixels to the main agent. |
| `background.py` | Queue scheduling, cancellation and main-agent wakeup. |
| `native_agent.py` | Scoped delegation to a native child and one-time execution of the approved drawing. |
| `delivery.py` | Confirmed-send termination, captions and connector notifications. |
| `provider.py` | Isolated Responses and Images API clients using shared host connections. |
| `references.py` | Character library and validated event/history image selection. |
| `search_references.py`, `tavily_search.py` | Reference retrieval and Tavily integration. |
| `quota.py` | Rolling usage, reservations and administrator exemptions. |

Keep plugin/tool names, configuration keys and persistent data compatible. Reuse host provider registrations and preserve one drawing request per admission.

Use English comments and logs, Google-style docstrings and conventional commits. Keep runtime syntax compatible with Python 3.10+ and test with AstrBot 4.30 on Python 3.12. Use feature branches for development and `release/*` only for stabilization.

## Tests

Use an isolated environment, not a running bot's environment:

```sh
python -m venv .venv
```

Activate it (`.venv/Scripts/Activate.ps1` on PowerShell, `source .venv/bin/activate` on Unix), then install the host and development dependencies:

```sh
git clone --depth 1 --branch v4.30.3 https://github.com/AstrBotDevs/AstrBot.git .test-core
python -m pip install ./.test-core -r requirements.txt -r requirements-dev.txt
python -m pytest -q
ruff format .
ruff check .
```

The commands above test the installed host package. To test another source checkout, install its dependencies in the same isolated environment and set `RESPONSES_IMAGE_TEST_CORE` to the directory containing its `astrbot/` package. No fixed plugin location inside that checkout is required.

PowerShell:

```powershell
$env:RESPONSES_IMAGE_TEST_CORE = 'C:/path/to/AstrBot'
python -m pytest -q
```

Unix:

```sh
RESPONSES_IMAGE_TEST_CORE=/path/to/AstrBot python -m pytest -q
```

Tests isolate runtime data in a temporary directory and replace model/network transports with offline fixtures. They cover generation, edits, reference isolation, quotas, cancellation races, delivery, connector payloads and history persistence; they do not contact QQ or paid model APIs.

CI tests the v4.30.0 and v4.30.3 releases. The native delegation tests use the host scheduler, child runner and SQLite store. Editing tests reload the main conversation from SQLite.

## Release preparation

Set the plugin version in `metadata.yaml` on a short-lived `release/X.Y.Z` branch from the reviewed feature branch. Use the branch for release preparation and final validation.

```sh
ruff format .
ruff check .
python -m pytest -q
python scripts/build_release.py
```

The standard-library build script validates metadata, configuration, Python 3.10 syntax and local imports. It writes `dist/astrbot_plugin_responses_image-vX.Y.Z.zip` and a `.zip.sha256` checksum. The installation ZIP contains runtime modules, dependency declarations, metadata, configuration, README, development instructions and license. Tests, Git history, caches and user data are excluded. File order, permissions, timestamps and line endings are normalized for reproducible builds with the same Python/zlib toolchain.

GitHub Actions also builds the installation package. After a successful `Check plugin` run, download the `plugin-installation-package` artifact from that run. The Ubuntu v4.30.3 job uploads the installation ZIP and SHA-256 file. The other jobs validate their own builds. Artifacts are retained for 30 days. Extract the Actions artifact wrapper and use the plugin ZIP inside it for installation or as a Release asset.

Complete source, tests and build scripts remain in Git. Create a source archive with:

```sh
git archive --format=zip --prefix=astrbot_plugin_responses_image/ --output=dist/astrbot_plugin_responses_image-source.zip HEAD
```

After review and merging the release branch, wait for all CI jobs to pass. Tag that commit with the version from `metadata.yaml` prefixed with `v`, download the artifact from its successful run, and attach its installation ZIP and checksum to the Release. Keep `repo` in `metadata.yaml` aligned with this repository.
