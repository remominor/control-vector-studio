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

The authenticated `GET /status` reports `worker_id`, `model_id`, `context`, `ambient_revision`, and
`uploaded_revision`. Studio sends the first three plus the revision it last read on every ambient
write; the listener answers `409` when any of them no longer matches, so a write queued for a replaced
worker cannot land on the new one. `ambient_revision` advances on every accepted ambient write and on
`POST /clear`, and `uploaded_revision` is the revision the inference hook actually applied — which is
what Studio shows as "the inference hook confirmed the vector upload".

`POST /rebind` to a non-loopback address is refused with `403`. That is deliberate: bind with
`SENSORY_HOST` instead of letting a network client widen the listener's reach. `SENSORY_ALLOW_REBIND=1`
restores the old behavior if you want it. Rebinding on localhost is unchanged.

## What is not exposed

The bridge acknowledges a setting before the model can upload it. Studio marks an upload confirmed
after a successful adapter call for that ambient revision. Behavioral evaluation still needs output
comparisons, especially with MTP and prompt-cache reuse.

Pulse controls and telemetry remain outside the Studio-facing feature set; the release uses
`GET /status` and `POST /ambient` only. `SENSORY_CORS_ALLOW_ORIGIN` stays unset unless a browser page
on another origin needs to read the API.
