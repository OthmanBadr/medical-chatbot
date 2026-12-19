# Architecture and model decisions

This records what was chosen, what it was compared with, and the evidence.
Measurements were taken on 2026-12-19 on the development laptop
(Intel i7-13700H, 24 GB RAM, no NVIDIA GPU) with Ollama 0.40.24.

## 1. Open-weight models only

**Decision:** every model (chat and embeddings) is an open-weight model that
runs on infrastructure we control.

**Why:** the project requires open-source models, and for a hospital the
stronger reason is data control: patient symptoms never leave the
deployment. Open weights also mean no per-message cost and no vendor
lock-in.

**Rejected:** hosted frontier APIs (Claude, GPT, Gemini). They give
better Arabic, better instruction following and guaranteed structured
output, but patient text would be sent to a third party, which needs data
agreements we cannot assume. Every model sits behind a Protocol
(`IntentClassifier`, `SafetyTriageModel`, `MedicalResponder`, `Embedder`),
so switching to a hosted model later is one new adapter.

## 2. Qwen3, instruct variant

**Decision:** Qwen3 instruct models. `qwen3:4b-instruct-2507-q8_0` locally,
an 8B model on a GPU for the demo.

**Why:** Apache 2.0 licence, multilingual, including Arabic, good
structured-output behaviour for its size, and several sizes in the same
family, so local and GPU deployments behave alike.

**Variant matters as much as family.** Ollama's default `qwen3:4b` tag is
the *thinking* build. It ignored both `think: false` and `/no_think`, spent
its whole 300-token budget reasoning in English, and never produced an answer
(about 30 s per call). The instruct build answers directly.

**Rejected:**
- Arabic-specialised models (Jais, ALLaM): stronger Arabic, but weaker on
  English and structured output, and larger.
- Llama: more restrictive licence.

These alternatives should be compared on the project's own test set if time
allows.

## 3. Serving: a model server behind an OpenAI-compatible API

**Decision:** the application is a lightweight HTTP client. A separate server
runs the model and exposes the OpenAI-compatible API (`/v1/chat/completions`,
`/v1/embeddings`):

| Environment | Server | `LLM_BASE_URL` |
|---|---|---|
| Laptop (CPU) | Ollama, quantized GGUF | `http://localhost:11434/v1` |
| Colab / GPU | vLLM, loading Hugging Face model IDs | `http://localhost:8000/v1` |

**Why:** one adapter code path for every environment, with the server chosen
by configuration. No PyTorch in the application. Schema-constrained JSON is
done by the server. The model loads once, outside the API process.
"OpenAI-compatible" names the request format only; nothing is sent to OpenAI.

**Rejected:** running Hugging Face `transformers` inside the API process. It
works with any model ID, but adds PyTorch as a dependency, is slow on CPU
because 4-bit loading mainly targets NVIDIA GPUs, loads the model in every
worker, and needs an extra library for constrained JSON. The Protocols
allow adding a `transformers` adapter later.

## 4. Structured output: constrained by the server, validated by Pydantic

**Decision:** the server constrains model output to the JSON schema of the
Pydantic contract (`IntentResult`, `ModelTriageResult`). The adapter then
validates the result with Pydantic before the workflow sees it. Every field
in the schema sent to the model is **required but nullable**.

**Evidence:** with optional fields, the model returned valid JSON that
silently dropped `"specialty_name": "cardiologists"` and
`"doctor_name": "سارة"`. With all fields required (but allowed to be null),
both were extracted. Valid JSON is not the same as correct JSON.

The model never produces hospital IDs. It copies names, and the
deterministic `HospitalEntityResolver` maps them to verified IDs.

## 5. Retrieval: hybrid BM25 + dense, fused with Reciprocal Rank Fusion

**Decision:** field-weighted bilingual BM25 and dense cosine search over
`qwen3-embedding:0.6b` vectors, combined with RRF (k = 60).

**Why:**
- BM25 alone was confidently wrong on paraphrases ("my tummy hurts" returned
  headache).
- Dense search alone can miss exact medical terms.
- RRF needs no score calibration between the two.
- If the embedding server fails, search falls back to BM25.

**Rejected:** FAISS. The knowledge base has 52 passages, and a linear scan
is instant at that size. FAISS can replace the scan behind
`MedicalRetriever` if the corpus grows.

## 6. Safety triage: rules first, model can only escalate

**Decision:** bilingual keyword rules (with negation and clause handling)
always run. A model assessment runs next to them. The final level is the
more severe of the two, so the model can raise urgency but never lower it. If
the model fails or returns invalid output, the rules stand alone. Emergencies
skip retrieval and booking completely.

**Why:** a safety decision must not depend only on a generative model, and
it must work when the model is down.

## 7. Query rewriting stays deterministic

**Decision:** follow-up questions are expanded with the last two user turns
(`RecentTurnsQueryRewriter`), without a model call.

**Why:** latency. On CPU each model call costs about 6–15 s, and a medical
turn already makes three (triage, intent, answer).

## 8. Measured latency (CPU only, median of 3 warm runs)

| Call | `qwen3:4b` (thinking, Q4) | `qwen3:4b-instruct-2507-q8_0` |
|---|---|---|
| Intent, English | 5.9 s | 6.2 s |
| Intent, Arabic | 6.0 s, wrong intent | 6.3 s |
| Medical answer, English | ~30 s, no answer | 9.6 s (63 tokens) |
| Medical answer, Arabic | ~30 s, no answer | 15.1 s (110 tokens) |
| Generation speed | 10–13 tok/s | ~9 tok/s |

Embeddings (`qwen3-embedding:0.6b`): about 49 s to embed all 52 passages
(cached on disk after the first run) and about 2 s per query.

**Consequence:** a medical turn takes about 25–30 s on this laptop. That is
acceptable for development, not for a demo. The demo runs on a Colab GPU
with vLLM; local CPU with Ollama remains the documented fallback.

## 9. Known limitations

- Knowledge-base passages are written for this project, have no source URLs
  and are not clinically reviewed.
- Safety rules are not clinically validated, and their reference URL could
  not be verified from the development network.
- The 4B model can misread dialect and once phrased an answer close to a
  diagnosis ("match migraine"). The prompt forbids diagnosis, but a small
  model does not always follow that.
