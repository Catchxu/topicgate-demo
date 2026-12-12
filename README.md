# TopicGate demo

Live demo for the CS 571 final presentation on TopicGate, topic-bottleneck delegation for private LLM inference.

The page lets the audience play the attacker. It shows what a method sends to the remote LLM and runs a linkage attacker in the browser: it embeds the message with BGE-small and ranks every record in the gallery by cosine similarity. The source record's rank says whether the message is linked.

- **Step 1 and 2, guess the source.** The class picks which of four records produced a message, then the attacker reveals its rank for each.
- **Step 3, both sides of the line.** Pick a case and what crosses the line (full record, KQ-SFT, TopicGate with 2, 4 or 8 words per topic, or a message typed live). The page shows the attacker's best guesses, the source record's rank, and which words lead the attacker to the source record (leave-one-out over words).

Keys: left and right arrows switch steps; A to D mark the class's guess; Enter reveals the attacker's pick.

## Placeholder data

The data is a placeholder until the experiment outputs are in. The page shows a "Placeholder data" tag while `meta.placeholder` is `true` in `data/cases.json`.

- The gallery is the public MedQA-USMLE test split (4 options), filtered to vignettes of at most 10 sentences: 969 records. The team's gallery has 968.
- The KQ-SFT and TopicGate (k = 1, w = 4) messages of the hyperthyroidism case come from the final presentation. All other messages and topics were written for the demo.
- The attacker is BGE-small (`Xenova/bge-small-en-v1.5`, int8), not the BGE-large attacker of the paper, so ranks differ from the reported linkage rates. BGE-large does not fit in a GitHub Pages site.

## Replacing the data

1. `data/gallery.json`: `[{ "id": "...", "text": "..." }]`, one entry per gallery record.
2. `data/cases.json`: the cases, their messages and the quiz rounds. Each quiz round lists four candidate record ids; pick the source record and three records on the same topic. Set `meta.placeholder` to `false`.
3. Re-embed the gallery and recompute the saved results:

   ```bash
   cd tools && npm install && node precompute.mjs
   ```

   This writes `data/gallery.f32` and `data/precomputed.json`. The page uses the saved results only when the attacker cannot load.

## Running locally

The page needs a web server, not `file://`:

```bash
python3 -m http.server 8000
```

Then open http://localhost:8000. Everything is served from this folder, so the demo runs offline.

## Contents

| Path | What it is |
|---|---|
| `index.html`, `styles.css`, `app.js` | The page |
| `data/` | Gallery, cases, gallery embeddings, saved attacker results |
| `models/Xenova/bge-small-en-v1.5/` | BGE-small ONNX model and tokenizer (MIT) |
| `vendor/` | transformers.js 4.3.2 and its ONNX Runtime WebAssembly files |
| `fonts/` | Atkinson Hyperlegible Next and Newsreader (SIL Open Font License) |
| `tools/precompute.mjs` | Embeds the gallery and runs the attacker on every saved message |

transformers.js 4.3.2 skips its local file check when `env.localModelPath` is a full URL, so `app.js` sets it to the relative path `models/`.

`vendor/transformers.min.js` differs from the published file in one place: a gist link was removed from a Whisper error message, because GitHub push protection flags its id as an API key.

## Sources

- MedQA: Jin et al., What Disease Does This Patient Have? A Large-Scale Open Domain Question Answering Dataset from Medical Exams, Applied Sciences 2021; split from `GBaker/MedQA-USMLE-4-options` on Hugging Face.
- BGE: Xiao et al., C-Pack: Packaged Resources to Advance General Chinese Embedding, arXiv:2309.07597.
