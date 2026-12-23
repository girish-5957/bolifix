# Connecting live services

Start with the [local demo](../README.md#quick-start). Run these commands in Bash from the repository root with the virtual environment active. Use a private, trusted computer. Keep secrets, data and model artifacts outside Git and cloud snapshots. Commands below assume Linux or WSL. Use separate terminals for the server and tests.

## 1. Check the current setup

```bash
source .venv/bin/activate
python -m scripts.check_setup
python -m pip check
```

The checker prints missing prerequisites without printing credentials. It checks local files, package availability and configuration. For Ollama it also queries the local list of models. A successful check does not verify a live subscription, model quality or a paid call.

| What you want to try | What you need to provide |
|---|---|
| Offline text and voice rehearsal | Only the core installation |
| Private review, Gnani or local Whisper in Studio | A private vault and the correct role token |
| Gnani speech | An account with Prisma streaming and Timbre access, credits and access to `api.vachana.ai` over HTTPS and WSS |
| Independent local recognition | A licensed, multilingual CTranslate2 Whisper checkpoint |
| Optional generated study notes | A running Ollama service with a tool-capable model |
| Telephone pilot | A Twilio Voice number, an authorized tester, a public HTTPS origin for the isolated phone service and a paid or eligible trial account |
| Real model evaluation | Approved data, independent reviewers and unseen speakers. This step cannot be replaced by mock calls |

## 2. Create private roles

Use a new private path on your own machine. Run the initializer **once**.

```bash
umask 077
export BOLIFIX_PRIVATE_DIR="$HOME/.bolifix-private"
python -m studio.config "$BOLIFIX_PRIVATE_DIR" delivery support
python -m scripts.check_setup --require core vault
```

This creates two local app identities and four role tokens per app. To use the delivery app, open `delivery-integration.token` privately in an editor, copy its contents to **Demo mode → Private role token**, and click **Apply**. Do not display that file on a recording or paste it into a chat. Give each reviewer only their own token. See [the full role and deletion procedure](STUDIO.md#private-workspace). Keep the directory mode at 0700. In a new shell export the path again without rerunning the initializer.

## 3. Connect Gnani Prisma and Timbre

1. Obtain an API key from your [Gnani Vachana](https://pypi.org/project/gnani-vachana/) account. Confirm streaming STT and TTS entitlement and pricing with the provider. Verify permission to process each recording before testing.
2. On a trusted local machine enter the key at the hidden Bash prompt below. On a managed host use its secure credential settings. Studio reads exported environment variables. Copying the legacy `.env.example` alone does not configure Studio.
3. Start Studio in that shell. Restart it after any settings change.

```bash
read -rsp 'Gnani API key (hidden) ' GNANI_API_KEY
echo
export GNANI_API_KEY
python -m scripts.check_setup --require core vault gnani
python -m uvicorn studio.api:app --host 127.0.0.1 --port 8101 --no-access-log
```

In **Recovery**, connect the integration token, select **Gnani Prisma**, pick the language and approve processing. Speak “Paanch nahi, pandrah packet chahiye.” End recording. Review the returned text. If a question is triggered, try **Speak with Timbre** and a spoken reply. Verify the proposed value or reject it. Leave retention off during a smoke test. Verify that the provider reports the expected calls and credit usage.

If you see a hold, check the key, account entitlement, microphone permission, provider status and WebSocket support. Some managed proxies can inject secrets into HTTPS requests but cannot carry the streaming authentication handshake. Use an authorized local environment if needed. Do not disable TLS checks. After stopping Studio, run `unset GNANI_API_KEY`.

## 4. Install the optional ML tools

For CPU-only Linux with Python 3.12 the following matches the tested PyTorch line. For different hardware use the [PyTorch installer](https://pytorch.org/get-started/locally/).

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -r requirements-ml.txt
python -m pip check
python -m scripts.check_setup --require core train
```

### Local inference

Read the license and model card for [Faster-Whisper tiny](https://huggingface.co/Systran/faster-whisper-tiny) first. Choose a reviewed revision. On a machine with authorized Hugging Face access, download to a private directory. The CLI is supplied by the Hugging Face Hub package.

```bash
export BOLIFIX_WHISPER_DIR="$HOME/.bolifix-models/faster-whisper-tiny"
hf download Systran/faster-whisper-tiny --local-dir "$BOLIFIX_WHISPER_DIR"
python -m scripts.check_setup --require core vault whisper
python -m uvicorn studio.api:app --host 127.0.0.1 --port 8101 --no-access-log
```

For reproducibility add `--revision` followed by the model's reviewed commit to the download command. The local folder must contain `model.bin`, `config.json` and `tokenizer.json`. Select **Local Whisper** and grant permission to process a short authorized clip. This provider runs after the utterance ends. Compare the transcript with an independent listener's reference. Tiny is a low-resource starting point. Evaluate larger checkpoints before making accuracy claims.

### Training and evidence

1. Agree on a consent protocol and verify provider terms before collection. Obtain permission separately for processing, retention, detector training, independent ASR training and named cross-app research as applicable.
2. Include real errors and representative clean controls. Use one pseudonym per speaker, consistently across participating applications. Never enter personal names as speaker codes.
3. Follow [the independent review steps](STUDIO.md#private-workspace). In **Model lab**, train on approved clips. Check test-set support, misses and false alarms per language, category, variety and app. A failed gate means collect better data or improve the model. Keep the sealed test cohort intact.
4. For optional ASR fine-tuning use a different checkpoint format. Review [multilingual Whisper tiny](https://huggingface.co/openai/whisper-tiny) and its terms. Use a trusted checkpoint with safetensors. The example excludes pickle weights.

```bash
hf download openai/whisper-tiny --local-dir "$HOME/.bolifix-models/whisper-tiny" \
  --include '*.json' '*.txt' '*.safetensors' '*.model'
```

Only after clearing licenses, data rights and ASR-specific consent, follow [the local training procedure](STUDIO.md#research-jobs). Review baseline and candidate word and character error rates. Protect the exported model and remove affected exports manually after withdrawal. These files do not replace any live recognizer automatically.

For collaboration, obtain explicit approval from every participating app and name them during retention. For potential Prisma customization, share only a proposal with the provider initially. Ask for a written customization process, permitted data uses, licensing, evaluation and deletion terms. The partner-count command does not authorize export or disclosure.

## 5. Add optional local generation

Install [Ollama](https://ollama.com/download) and start the local service, using `ollama serve` if it is not already running. Choose a tool-capable model that fits your hardware and whose license you accept. One example is [Qwen3 4B](https://ollama.com/library/qwen3:4b).

```bash
ollama pull qwen3:4b
export BOLIFIX_OLLAMA_MODEL=qwen3:4b
python -m scripts.check_setup --require core coach
python -m uvicorn studio.api:app --host 127.0.0.1 --port 8101
```

Choose a topic under **Learn**. Check whether the UI reports retrieval only, local selection or a reviewed generated note. A missing model, invalid citation or unsupported claim falls back to source cards. The local model receives fixed educational content. Never send it private recordings or credentials. For MCP run `python -m studio.mcp_server` as a stdio server in an MCP client, using the repository as the working directory and the virtual environment's Python.

## 6. Test an inbound phone call

The optional adapter uses [Twilio Voice Gather](https://www.twilio.com/docs/voice/twiml/gather) for speech recognition and keypad input. It runs the Studio rule policy in an isolated service. It has no vault, no outbound dialer and no order execution. Twilio processes the phone call and may retain data under its own policies. Use synthetic phrases with an authorized tester. Review recording, speech, privacy and local telephony rules before any call.

1. Obtain a voice-capable number in [Twilio Console](https://console.twilio.com/). Check supported regions, pricing, trial limits, verified caller requirements and language availability. Locate the Account SID and Auth Token. Use the actual signing token for the appropriate account with the SDK's local request validator.
2. Configure a private test hostname with valid public HTTPS. Route only `POST /voice` and `POST /voice/*` to the isolated phone server on port 8110 through a trusted reverse proxy or development tunnel. Apply rate limits and a 32 KiB request cap. Disable access logs for these paths. **Never forward the Studio, Streamlit or v1 research ports.**
3. In a separate shell without the private vault or Gnani credentials, enter the phone settings. Use international numbers beginning with `+`. The allowed caller is your test handset. The destination is the Twilio number. No credential belongs in a URL or the repository.

```bash
source .venv/bin/activate
python -m pip install -r requirements-phone.txt
read -rp 'Public HTTPS origin, no path ' BOLIFIX_VOICE_ORIGIN
read -rp 'Account SID ' TWILIO_ACCOUNT_SID
read -rsp 'Auth token (hidden) ' TWILIO_AUTH_TOKEN
echo
read -rp 'Twilio voice number ' TWILIO_NUMBER
read -rp 'Allowed test caller ' BOLIFIX_TEST_CALLER
export BOLIFIX_VOICE_ORIGIN TWILIO_ACCOUNT_SID TWILIO_AUTH_TOKEN TWILIO_NUMBER BOLIFIX_TEST_CALLER
export BOLIFIX_CALL_LANGUAGE=en-IN
python -m scripts.check_setup --require phone
python -m uvicorn studio.phone:create_app --factory --host 127.0.0.1 --port 8110 --workers 1 --no-access-log
```

4. In the number's Voice configuration set **A call comes in** to **Webhook**, **HTTP POST**, and the exact value of your public origin followed by `/voice`. Save. The URL must match exactly for [signature validation](https://www.twilio.com/docs/usage/security#validating-requests). Do not append a query string. For Hindi, switch the language variable to `hi-IN` and restart.
5. Call from the authorized handset. Press 1 only if you agree to speech processing. Say “not five, fifteen packets,” then “fifteen.” Press 1 to confirm or 2 to reject. Repeat with a refusal and two ambiguous replies. No test should place an order. If the service returns 403 check the origin, route, account, caller and destination. Never remove signature validation.
6. Disable the webhook, stop the test tunnel and unset the Auth Token once done. Use one worker because sessions are in memory and callbacks expire after five minutes. Caller ID filtering is only a demo restriction. It is insufficient to establish identity for a real transaction.

## 7. Verify the full installation

After installing both optional requirements files, the following tests need no provider account. They use synthetic fixtures, signed simulated callbacks and a tiny randomly initialized transformer. In a separate activated terminal run the last two commands while Studio is on port 8101.

```bash
python -m pip check
python -m pytest -q
python -m scripts.benchmark_studio
python -m scripts.studio_smoke
python -m scripts.order_demo
```
