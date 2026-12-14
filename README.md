# Control Vector Studio

A local web panel for steering a model through llama-swap. Studio runs as a small CPU-only service and controls the running model's shared steering state. Your chat client can keep using the same model independently.

## Run from Git on Unraid

Clone the repository on the Docker host and copy `.env.example` to `.env`. Set `STUDIO_UPSTREAM_URL` to your llama-swap HTTPS base URL. Set `STUDIO_BIND_ADDRESS` to the Unraid LAN IP and `STUDIO_ALLOWED_HOSTS` to the IP or hostname you enter in the browser. List both, separated by commas, if you use both. The default bind address is loopback.

Set `STUDIO_STATE_VOLUME` to an absolute path under Unraid appdata if you want presets stored there. Create the directory and make it writable by UID and GID 1000. If you omit it, Compose creates a named volume. Keep any upstream bearer token in the local `.env` file.

```sh
git clone https://github.com/remominor/control-vector-studio.git
cd control-vector-studio
cp .env.example .env
# Edit .env for your LAN and llama-swap service.
docker compose up -d --build
```

Open `http://<unraid-lan-address>:8765`. The Studio UI grants steering control to clients that can reach it, so publish it only on your trusted LAN. Choose an engine profile and click **Connect** to access its steering. That can start the model and swap out another one. **Refresh** reconciles the current steering, **Reset all** clears Studio-managed steering, and the four preset slots save or apply complete mixes.

The Compose setup defaults to Basalt and the model ID `basalt-qwen4-35b-vector`. Studio exposes all 32 vectors in the Qwen4 collection through `/upstream/<model>/control-vectors`. Each of the eight axes has a slider for its two directions and an expandable section for its debias projection and signed mean difference.

Basalt needs the collection under a configured `--steer-dir`. Studio uses `/mnt/storage/models/qwen4-35b-a3b/vectors` by default and loads files on demand at layers 2–38. Set `STUDIO_BASALT_VECTOR_DIR` if that absolute path differs on the **Basalt host**. The Studio container needs HTTPS access to llama-swap, with no GGUF mount.

Current Basalt supports 32 registry entries, so a full Stage 7 manifest can preload the entire collection. Studio applies a mix directly to those entries. With a partial manifest, Studio loads the missing files on demand and reclaims only its own registrations when more space is needed. Set `STUDIO_BASALT_REGISTRY_CAPACITY=8` for an older eight-slot engine. Use `STUDIO_MODEL` if your llama-swap model ID differs.

GitHub Actions tests the image and publishes it to GHCR on each push. Images are tagged with the full commit SHA. Pushes to `main` also update `latest`. The Git deployment above builds from your checkout and works independently of registry access.

## Use all three engine profiles

On Unraid, set `STUDIO_CONFIG_VOLUME` to an existing private directory and `STUDIO_PROFILES_FILE=/config/profiles.toml` in `.env`. Copy [profiles.example.toml](profiles.example.toml) into that directory as `profiles.toml`. Set the model IDs, remote vector paths, and Orthia's bridge URL — `http://` on a trusted LAN, or `https://` when the listener serves TLS. Profiles inherit `STUDIO_UPSTREAM_URL` unless they give their own llama-swap URL. Put the bridge's CA certificate in that directory only for a TLS listener, and set `STUDIO_SENSORYBRIDGE_TOKEN` in the local environment. Studio warns at startup if a bridge profile sends its token over plaintext `http://`, so restrict the listener port to the Unraid host in the engine firewall. [Orthia listener setup](deploy/sensorybridge.md)

Selection checks llama-swap availability. **Connect** opens steering for the selected profile and may start the model. If Orthia has no observed inference context, Connect sends one short warm-up request. Ambient values confirmed by the bridge and uploads confirmed by the inference hook appear separately. Reset clears strengths Studio changed in the current worker and leaves external values alone. If Studio restarts, it treats existing settings as external until they are cleared at their source.

Use different profile IDs for different models and presets. Set the same `shared_target` on profiles that use different aliases or URLs to reach the same engine context. Profiles with the same configured model and llama-swap URL, or the same bridge URL, share a lock automatically. Assign `adopt_legacy_presets = true` to at most one profile per legacy backend. It uses the old presets until you first save to the profile's own file. With no profiles file, the existing environment settings and preset paths still apply.

## Use a remote ik_llama.cpp engine from Unraid

Set `STUDIO_BACKEND=gemma` in `.env` and set `STUDIO_MODEL` to the ik_llama.cpp model ID in llama-swap. With the default Compose settings, `STUDIO_VECTOR_DIR=/mnt/storage/models/gemma4/vectors` refers to the absolute path **on the ik_llama.cpp host**. If ik_llama.cpp runs in a container, use the path inside that container. Studio sends each path through llama-swap and ik_llama.cpp opens the GGUF when the slider needs it. Keep the files with the engine. The Studio service on Unraid needs no mount.

## Run directly

```sh
uv sync --locked
STUDIO_BACKEND=basalt STUDIO_UPSTREAM_URL=https://llama-swap.example.net \
  uv run uvicorn studio.main:app --host 127.0.0.1 --port 8765 --workers 1
```

| Setting | Behavior |
| --- | --- |
| `STUDIO_BACKEND` | Use `basalt` for Basalt and `ik_llama` for ik_llama.cpp. The legacy `gemma` name still works and remains the direct-run default. |
| `STUDIO_UPSTREAM_URL` | llama-swap base URL. Direct runs default to `http://127.0.0.1:8080`. |
| `STUDIO_MODEL` | llama-swap model ID. Defaults to `basalt-qwen4-35b-vector` or `wicked-stuff-vector`, depending on the backend. |
| `STUDIO_UPSTREAM_TOKEN` | Optional upstream bearer token. |
| `STUDIO_ALLOWED_HOSTS` | Additional allowed UI hostnames or IPv4 addresses, comma-separated and without ports. |
| `STUDIO_VECTOR_DIR` | Absolute vector path as seen by ik_llama.cpp, defaulting to `/mnt/storage/models/gemma4/vectors`. |
| `STUDIO_CHECK_LOCAL_VECTORS` | Direct Gemma runs check the directory locally by default. Compose defaults to `0` so the files can live on a separate inference host. For remote direct runs, set `0`. |
| `STUDIO_MULTI_AXIS` | Basalt enables combined steering by default. For Gemma, use `1` after verifying combined steering on the target. |

Use one Studio worker per model so requests share a lock. Basalt and Gemma presets use separate files under `$XDG_STATE_HOME/control-vector-studio`, or `~/.local/state/control-vector-studio` for a direct run. The original Gemma preset file is still used.

## Verify

```sh
uv run --locked pytest -q
docker build --target test .
```

To check the control-vector files, run `uv run python -m studio.verify` where the files are readable. It resolves the same paths the engine resolves, a profile's `vector_overrides` included, so a file the worker will never open cannot pass the check and a file it will open cannot be missed. `--profile <id>` selects a profile from `profiles.toml` (default: `default_profile`), and `--profiles-file <path>` points at the file the container mounts; `STUDIO_PROFILES_FILE` is the default for both.

A container cannot read vectors that live on the inference workstation, so the check is split in two. Record what the engine resolves, on the engine host:

```sh
python -m studio.verify --profiles-file /path/to/profiles.toml --profile orthia --emit-manifest orthia-vectors.json
```

The manifest holds the resolved path, byte size, embedding width, dense layer range, dtype and tensor count of every vector that profile uses. A path that is not readable there is listed with the reason rather than aborting the run, so an incomplete manifest still names the gap. Copy it to the machine that runs Studio and check it there:

```sh
uv run python -m studio.verify --profile orthia --check-manifest orthia-vectors.json
```

That check refuses a manifest emitted for a different profile or model, a vector that has gone missing or appeared since, a direction stored as F16 (a stock `llama.cpp` fork will not apply it), and files whose width or layer range would load as unequal dense layouts. Manifests describe `ik_llama.cpp` files.

To check live steering end to end, set the target environment and add `--live`. The live check may start or swap a model and temporarily changes shared steering. Run it with other clients idle. It checks steering and generation, then restores the starting Studio-compatible strengths.

The Studio API accepts integer percentage points in steps of five. Read the current revision and strengths from `GET /api/state`, then send `{"revision":"…","strengths":{…}}` to `PUT /api/steering`.


With profiles configured, use `GET /api/profiles` to list them. Use `/api/profiles/{id}/availability` for discovery without starting a model, then `POST /api/profiles/{id}/connect` with `X-Studio-Action: connect` to open the engine. The same prefix exposes `state`, `steering`, `presets`, and `adopt`. `POST …/adopt` with `X-Studio-Action: adopt` and the current revision takes ownership of ambient strengths that another client set on the same worker; it writes nothing to the engine. The old unscoped endpoints address the default profile.

## Vector Workshop

Open **Vector Workshop** to inspect a local control-vector GGUF and see its stored layers, embedding width, data types, and layer norms. The model hint and dimensions help you check the target. They cannot verify that the vector was trained for a particular checkpoint.

Select an inclusive layer range to export a masked F32 or F16 vector. Studio preserves the tensor names and layout, zeros the directions outside the range, and records the source hash and mask bounds inside the export. Originals and exports are stored by hash in the Studio state volume.

Download the export and copy it manually to the inference host. To use the export for an existing ik_llama direction in Studio, add its absolute engine-side path to that profile's overrides and restart Studio. For example:

```toml
[profiles.ik_llama.vector_overrides]
"language.simple" = "/mnt/storage/models/gemma4/derived/simple-layers-18-26.gguf"
```

This changes the path for that direction in this profile. The source vector remains available on disk. Other profiles retain their own paths.
