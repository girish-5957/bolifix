# Engineering walkthrough

Follow one decision from speech input to a verified field, then trace the independent learning pipeline.

## Six practical lessons

| Study | Trace in the code | Practice task and success criterion |
|---|---|---|
| 1. DSA, OOP and testing | `backend/asr_review.py`, `studio/policy.py`, `studio/schema.py` | Draw the conversation states. Add a test for a negative reply and a test for a duplicate confirmation. Explain why confirmation belongs to the session object |
| 2. Speech and signal processing | `studio/audio.py`, `cepstral_stats` in `studio/policy.py` | Compare quiet and clipped synthetic PCM. Explain sampling, 16 kHz, a 25 ms window, FFT, mel filters and the discrete cosine transform. Show why these features alone cannot identify an accent |
| 3. Classical ML and statistics | `studio/detector.py` | Derive the sigmoid gradient, then vary the five-to-one cost ratio. Select a threshold on validation only. Compare misses and unnecessary prompts on an untouched holdout |
| 4. Deep learning | `studio/finetune.py` and `test_offline_whisper_roundtrip` | Run the tiny-model test. Explain encoder freezing, decoder teacher forcing, masking, AdamW and gradient clipping. Explain how WER can improve while quantity accuracy worsens |
| 5. GenAI and retrieval | `studio/coach.py`, `studio/mcp_server.py` | Follow a topic through retrieval, tool selection, generation and criticism. Inject an invalid citation in a test. Verify that only the approved knowledge base is used and no tool can approve a record |
| 6. Backend and MLOps | `studio/api.py`, `studio/vault.py`, GitHub Actions | Trace an authorized event across a WebSocket, SQLite transaction, blind reviews, approval, train job and rollback. Delete a contributing record and verify that all affected active deployments disappear |

## A worked example

Suppose the primary recognizer outputs “five packets” and the second outputs “fifteen packets”. The number sequences differ. This is strong evidence of uncertainty even before a learned model has enough examples. The app asks for the final quantity. The reply “pandrah” maps to 15, which is only a proposal. The speaker verifies it. A customer can change their mind during a call, so storing 15 as the exact reference for the original recording would create a false training label.

Consider a linear model with just one binary feature, whether confidence is low. With weight 2 and intercept −1, a low-confidence input scores approximately 0.73. An ordinary input scores approximately 0.27. A threshold of 0.5 asks only on low confidence. A threshold of 0.8 asks on neither. If a missed correction costs five times an interruption, evaluate `5*FN + FP` and choose the validation threshold with the smallest cost. The actual detector learns multiple weights and protects hard rules independently of the score.

## Algorithms and design you can defend

- **Levenshtein dynamic programming.** Each cell needs the left, upper and diagonal neighbors. Save the current and previous rows for O(mn) time and O(n) auxiliary space. The two-row version gives distance without reconstructing the full alignment. To reconstruct an alignment in limited memory, study Hirschberg's algorithm.
- **Hash maps and sets.** PCM fingerprints group identical audio in expected O(k) lookups for k clips after reading the input bytes. Computing the hashes costs O(total bytes). Indexes over app and expiry support scoped database access.
- **State machine and bounded memory.** `Conversation` owns the state and validates transitions. `deque(maxlen=500)` keeps decision latency samples bounded. Appending is O(1). Computing a percentile is a separate operation over the window.
- **OOP and typing.** Pydantic request models inherit common validation settings. `Start` specializes `Input`. A `Scorer` protocol lets the policy use a compatible scorer without depending on the implementation. A `Detector` holds weights and inference behavior. A `Vault` encapsulates persistence and transactions. Explain why composition suits a rule engine plus a replaceable scorer.
- **Vector retrieval.** Character TF-IDF produces lexical embeddings. SQLite with sqlite-vec computes cosine distance. These are exact small-corpus comparisons, not a large approximate-nearest-neighbor index. A good next experiment compares semantic embeddings and lexical retrieval with recall@3 on multilingual paraphrases.
- **Agent workflows.** LangChain supplies a typed retrieval tool, LangGraph coordinates state, and MCP exposes read-only tools to a local client. Optional local LLM roles select, teach and critique. This is constrained orchestration. The model has no authority over caller intent, real payments, consent or promotion. A critic can also be wrong.
- **ML operations.** Model weights, feature ordering, membership digest and metrics are tracked together. Compare promoted models against a stable baseline, monitor for drift, and keep a human-controlled rollback. Explain why high validation accuracy is insufficient with few positive examples.

## Primary reading

Follow each package’s documentation for the installed version.

[Gnani SDK](https://pypi.org/project/gnani-vachana/) · [PocketSphinx](https://pypi.org/project/pocketsphinx/) · [scikit-learn](https://pypi.org/project/scikit-learn/) · [Transformers](https://pypi.org/project/transformers/) · [LangGraph](https://pypi.org/project/langgraph/) · [MCP Python SDK](https://pypi.org/project/mcp/)
