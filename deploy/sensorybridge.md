# SensoryBridge on the Orthia host

The first Orthia profile uses the HTTPS listener in this patch. It serves status and persistent ambient steering with a bearer token. The LAN listener uses a fixed private IP and port and rejects requests for file loading, rebinding, global clear, pulses, and telemetry. Preload approved senses from a local directory when starting the worker.

Apply [sensorybridge-lan.patch](sensorybridge-lan.patch) to SensoryBridge at revision `dc7ea14b73bad1851751ffe74fc354148fca02c6` in a separate checkout or branch. [Pinned upstream source](https://github.com/SammCheese/llamacpp-sensorybridge/tree/dc7ea14b73bad1851751ffe74fc354148fca02c6)

```sh
git apply --check /path/to/control-vector-studio/deploy/sensorybridge-lan.patch
git apply /path/to/control-vector-studio/deploy/sensorybridge-lan.patch
cargo test --locked --workspace
cargo build --locked --release -p sensory_payload
```

Configure the Orthia worker's environment. Keep the production configuration in place until an isolated worker passes your tests.

```dotenv
LD_PRELOAD=/path/to/sensorybridge/target/release/libsensory_payload.so
SENSORY_HOST=192.168.1.50
SENSORY_PORT=7777
SENSORY_LAN_MODEL=orthia-31b-sensory
SENSORY_LAN_TOKEN_FILE=/private/orthia/token
SENSORY_LAN_CERT_FILE=/private/orthia/cert.pem
SENSORY_LAN_KEY_FILE=/private/orthia/key.pem
SENSORY_SENSES_DIR=/path/to/approved/senses
```

Use a random token of at least 32 characters and restrict permissions on the token and private key files. Use a certificate with a subject alternative name matching the hostname or IP that Unraid uses. Give Studio the CA certificate and the same token. Restrict port 7777 to the Studio host in the Orthia host firewall. Keep the endpoint on the LAN.

Set `SENSORY_LAN_MODEL` to the exact llama-swap model ID in the Studio profile. The listener reports the model, worker instance, and observed inference context. An ambient write checks the worker, context, and last observed ambient revision. A model restart invalidates stale writes.

The bridge acknowledges settings before the model can upload them. Studio marks an upload confirmed after a successful adapter call for that ambient revision. This confirms the vector reached the inference hook. Behavioral evaluation still needs output comparisons, especially with MTP and prompt-cache reuse.
