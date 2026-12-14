# SensoryBridge on the Orthia host

The Orthia profile talks to the SensoryBridge listener in the inference worker directly. Vector Studio
on Unraid sends steering requests to the workstation over the LAN; no relay, tunnel, or reverse proxy
sits in between. Model lifecycle still goes through llama-swap.

The patch adds an optional authenticated listener: a bearer token on every route, a LAN bind that
refuses to come up unauthenticated, worker identity that a steering client must echo back, remote
rebinding off by default, opt-in CORS, and optional TLS. Apply
[sensorybridge-lan.patch](sensorybridge-lan.patch) to SensoryBridge at revision
`dc7ea14b73bad1851751ffe74fc354148fca02c6` in a separate checkout or branch.
[Pinned upstream source](https://github.com/SammCheese/llamacpp-sensorybridge/tree/dc7ea14b73bad1851751ffe74fc354148fca02c6)

```sh
git apply --check /path/to/control-vector-studio/deploy/sensorybridge-lan.patch
git apply /path/to/control-vector-studio/deploy/sensorybridge-lan.patch
cargo test --locked --workspace
cargo build --locked --release -p sensory_payload
```

GitHub Actions does this on every push to this repository, in the `bridge` job of
[image.yml](../.github/workflows/image.yml), so the patch cannot drift from the pinned revision without
a red check. An authenticated listener binds exactly the port it was configured with rather than moving
to the next free one, and refuses request bodies over 64 KiB. If that port is taken, the listener logs
`FATAL: Could not bind …` and stays down — the worker keeps inferring, it just has no steering API — so
nothing points Studio at a port nobody configured.

## Configure the Orthia worker

Keep the production configuration in place until an isolated worker passes your tests.

```dotenv
LD_PRELOAD=/path/to/sensorybridge/target/release/libsensory_payload.so
SENSORY_HOST=192.168.1.50
SENSORY_PORT=7777
SENSORY_API_TOKEN_FILE=/etc/sensory/token
SENSORY_API_MODEL=orthia-31b-sensory
SENSORY_SENSES_DIR=/path/to/approved/senses
```

`SENSORY_HOST` may be a specific LAN address or `0.0.0.0`. A non-loopback bind **requires** a token:
without one the payload logs the reason and binds `127.0.0.1`, so an unauthenticated worker never
becomes a network steering endpoint by accident.

Use a random token of at least 32 printable characters. Prefer `SENSORY_API_TOKEN_FILE` over
`SENSORY_API_TOKEN` so the secret stays out of `ps`, unit files, and container inspection. Restrict
permissions on the token file. Set `SENSORY_API_MODEL` to the exact llama-swap model ID in the Studio
profile; the listener reports it as `model_id` and Studio refuses a bridge that belongs to a different
model. The `injector` CLI reads `SENSORY_API_TOKEN` or `SENSORY_API_TOKEN_FILE` from its own
environment and sends the same credential, so `--senses-dir` and `--host` keep working against a
protected worker. Export the same variable in the shell you run it from, or preload approved senses
with `SENSORY_SENSES_DIR` in the worker environment.

llama-swap usually watches its config file. Saving `config.yaml` reloads it and **unloads whichever
model is currently serving**, cutting in-flight requests — make the edit while the engine is idle, or
restart the service yourself so you pick the moment.

Then restrict the port to the Studio host in the workstation firewall:

```sh
sudo ufw allow from 192.168.1.20 to any port 7777 proto tcp
sudo ufw deny 7777
```

## Point Studio at it

In `profiles.toml`, `steering_url` accepts `http://` or `https://`, and the token stays server-side as
an environment variable name:

```toml
[profiles.sensorybridge]
backend = "sensorybridge"
label = "Orthia"
model = "orthia-31b-sensory"
steering_url = "http://192.168.1.50:7777"
steering_token_env = "STUDIO_SENSORYBRIDGE_TOKEN"
```

Set `STUDIO_SENSORYBRIDGE_TOKEN` in the local environment. Studio logs a warning at startup when a
bridge profile uses plaintext `http://`, because the bearer token then travels unencrypted across the
LAN — the firewall rule above is the compensating control.

To serve TLS instead, set both files on the worker and give Studio the CA it trusts:

```dotenv
SENSORY_TLS_CERT_FILE=/etc/sensory/cert.pem
SENSORY_TLS_KEY_FILE=/etc/sensory/key.pem
```

```toml
steering_url = "https://orthia.example.lan:7777"
steering_ca_file = "/config/orthia-ca.pem"
```

Use a certificate whose subject alternative name matches the hostname or IP Studio connects to. A
half-configured TLS pair is fatal on purpose: the listener would rather not start than send a token in
the clear that you asked it to protect.

## Check the listener

```sh
curl -s -o /dev/null -w '%{http_code}\n' http://192.168.1.50:7777/status                        # 401
curl -s -H "Authorization: Bearer $(cat /etc/sensory/token)" http://192.168.1.50:7777/status    # 200
```

The authenticated `GET /status` reports `worker_id`, `model_id`, `context`, `ambient_revision`,
`uploaded_revision`, `sense_details`, and `upload_state`. Studio sends the first three plus the revision
it last read on every ambient write; the listener answers `409` when any of them no longer matches, so a
write queued for a replaced worker cannot land on the new one. `ambient_revision` advances on every
accepted ambient write, on `POST /clear`, and when the inventory or the effective layer, mode, throttle
or decode-only settings change — a sense loaded in another window invalidates the blend the worker was
holding, and Studio re-reads it instead of waiting for a confirmation that never comes.

`upload_state` is what the inference hook actually did about the blend, and it is the field that
separates "Studio stored the value" from "Orthia is steering":

| `upload_state` | Studio says | what to do |
| --- | --- | --- |
| `pending` | waiting for an inference upload | generate something; the hook uploads on the next decode step |
| `applied` | the inference hook confirmed the vector upload | nothing |
| `unchanged` | the hook already holds the requested mix | nothing; the revision is satisfied without an upload |
| `failed` | the hook refused the upload, and will retry | check `last_cvec_rc` and the worker log |

A refusal is not terminal: the worker drops the cached blend and retries with a backoff that doubles per
consecutive failure and stops growing at 1024 steps. If a worker keeps refusing, the cause is in the
worker, not in the listener.

`POST /rebind` to a non-loopback address is refused with `403`. That is deliberate: bind with
`SENSORY_HOST` instead of letting a network client widen the listener's reach. `SENSORY_ALLOW_REBIND=1`
restores the old behavior if you want it. Rebinding on localhost is unchanged.

## Steering someone else set

Another client — the `injector` CLI, a script, a second Studio — can set ambient strength on the same
worker. Studio shows those axes as read-only and refuses to overwrite them, because silently writing
over a value it did not set is how a shared worker becomes unreadable. To take them back, press
**Take over steering**; Studio claims ownership of the current values without writing anything to the
engine, so the axes become editable and **Reset all** clears them. Confirm before doing this on a
worker someone else is driving.

Adoption is per Studio process and does not survive a restart, which is the safe direction: after a
restart those axes go read-only again until you claim them deliberately.

An authenticated client can still reach `POST /load`, `/clear`, `/pulse` and `/config` with the token.
The token authenticates the whole listener; it does not scope what each client may do. Keep the token
on the Studio host and the workstation, not in a browser.

## What is not exposed

Behavioral evaluation still needs output comparisons, especially with MTP and prompt-cache reuse: the
worker can accept a control vector and still not visibly change what it writes, and a speculative
multi-token batch never satisfies a revision.

Pulse controls and telemetry remain outside the Studio-facing feature set; the release uses
`GET /status` and `POST /ambient` only. `SENSORY_CORS_ALLOW_ORIGIN` stays unset unless a browser page
on another origin needs to read the API.
