# Running the companion on a GPU server

These files move the same code from a laptop to a rented GPU server, where a larger
model and more than one conversation fit.

> **Not yet run on a real server.** The scripts were written and syntax-checked on the
> development laptop. Expect to fix small things on the first run, and please record
> what you changed.

| File | What it does |
|---|---|
| [push.sh](push.sh) | Builds the web client and copies the project to the server. Run on your computer. |
| [setup.sh](setup.sh) | Installs uv and Ollama, pulls the model, and starts the app as a service. Run on the server. |
| [companion.service](companion.service) | The systemd service for the app. |
| [companion.env.example](companion.env.example) | Server settings; becomes `/etc/companion.env`. |
| [Caddyfile](Caddyfile) | HTTPS with a password, for when other people need to reach it. |

## What you need

- A server with an NVIDIA GPU, **Ubuntu 24.04**, the NVIDIA driver already installed
  (pick the provider's GPU image), and a public IP address. 16 GB of GPU memory or more
  gives room for a larger model.
- **Incoming UDP must be allowed.** The audio travels over UDP on ports the two sides
  agree on at connection time. A provider that only forwards TCP ports cannot carry it
  without a TURN relay.
- SSH access as root.

The plan was to try this first on an hourly instance (a Scaleway L4-1-24G, 24 GB, was
about €0.79 per hour when checked in December 2026; confirm the price before you start)
and to move to a monthly server only if the hourly test goes well. **Delete the instance
when you finish.** A stopped instance can still be billed.

## 1. First run, private

```sh
# On your computer, in the project folder:
deploy/push.sh root@SERVER_IP

# Then, once:
ssh root@SERVER_IP bash /opt/companion/deploy/setup.sh
```

`setup.sh` takes ten minutes or so, mostly downloads. When it finishes, the app is
running but listens only on the server's own localhost. Open a tunnel and leave it
running:

```sh
ssh -L 7860:localhost:7860 root@SERVER_IP
```

Then open <http://localhost:7860> on your computer. The page arrives through the tunnel,
so the browser treats it as local and allows the microphone. The audio itself goes
straight to the server over UDP.

Nobody else can reach the app in this mode. That is the right mode until the safety
evals pass on the server (step 2).

If the page loads but stays on "Connecting", the audio path is blocked. Check that the
provider's firewall allows incoming UDP, then look at `journalctl -u companion -n 80`.

## 2. Check it before anyone else uses it

A different GPU, driver or model can change how the model answers. Run the evals on the
server, against the model it will really use:

```sh
ssh root@SERVER_IP
cd /opt/companion
run() { runuser -u companion -- env HOME=/home/companion uv run --frozen python -m "$@"; }

run evals.crisis          # must report 0 misses
run evals.answers         # must report 0 wrong
run evals.classifiers
run evals.conversations   # read the transcripts
run evals.benchmark
run evals.voice_loop
```

## 3. Try a larger model

The reason to rent a GPU. Pull a model, run the same evals against it, and switch only
if it does at least as well as the default on safety:

```sh
ollama pull gemma3:12b
COMPANION_LLM_MODEL=gemma3:12b run evals.crisis      # and the other evals, same way
```

To switch, set `COMPANION_LLM_MODEL` in `/etc/companion.env` and run
`systemctl restart companion`. The prompts were tuned on gemma3:4b, so a larger model
may need small changes; the evals show where. Models that think before answering need
`COMPANION_LLM_EXTRA_BODY='{"reasoning_effort":"none"}'`, or the voice waits for the
thinking to finish.

Check the licence of whichever model you settle on before any public use. Some model
licences restrict health-related uses.

## 4. Letting someone else try it

Only after step 2 passes. The browser needs HTTPS to allow the microphone on any address
other than localhost, and Caddy provides it:

```sh
apt install -y caddy
caddy hash-password                      # choose a password, copy the hash it prints
cp /opt/companion/deploy/Caddyfile /etc/caddy/Caddyfile
nano /etc/caddy/Caddyfile                # set your address and paste the hash
systemctl restart caddy
```

Ports 80 and 443 must be open. The password in the Caddyfile keeps strangers out while
you test. Share the address and the password only with people who know this is an
experimental AI, not a therapist.

Some people's networks block direct UDP (offices, some mobile networks). They need a
TURN relay. Add one to `COMPANION_ICE_SERVERS` in `/etc/companion.env`:

```sh
COMPANION_ICE_SERVERS='[{"urls":"stun:stun.l.google.com:19302"},{"urls":"turn:HOST:3478","username":"USER","credential":"PASSWORD"}]'
```

The browser receives these credentials, so use short-lived ones from your TURN provider
for anything beyond a small private test.

## After a code change

```sh
deploy/push.sh root@SERVER_IP
ssh root@SERVER_IP 'chown -R companion: /opt/companion && systemctl restart companion'
```

If `pyproject.toml` or `uv.lock` changed, run `setup.sh` again instead; it is safe to
repeat.

## What is not done

- **No load test.** Whisper and Kokoro are loaded once on the GPU and shared, and
  Ollama is set to run four requests at once, but nobody has measured how many
  conversations one GPU carries before replies slow down.
- **No rate limiting or accounts.** The Caddy password is the only gate.
- **Not ready for the public.** That needs review of the crisis wording by a licensed
  clinician, a legal check for each place it is offered (some US states restrict AI
  products that present themselves as therapy, and several places require telling
  people clearly that they are talking to an AI), a privacy policy, helplines for the
  person's own country, and a product name that does not say "therapist".
