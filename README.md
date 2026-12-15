# TopicGate demo

Live demo for the CS 571 final presentation on TopicGate, topic-bottleneck delegation for private LLM inference.

The page is one animated scene. A plaza holds 90 of the patients whose records the remote side could already have (the deck's attacker with strong background knowledge); one of them, marked with a violet ring, is the patient who needs help. Beyond a dashed line stands a robot: the remote LLM, which answers the question and is also the curious party.

The message flies across the line to the remote LLM. The remote LLM embeds it with BGE-small in the browser, ranks every record in the gallery by cosine similarity, and sweeps the searchlight on its antenna over the plaza: the more a patient's record looks like the message, the brighter that patient glows. The number under the robot is the patient's rank among all records, and the robot's face gives the verdict: a devil with horns at rank 1 (found), a thinking face up to rank 20, and a dizzy face with a wandering beam beyond that. The answer then flies back to the patient, marked with a tick when it helps and a question mark when the message was too vague to help. A typed message gets no mark, since the page cannot judge its answer.

Three ways to write the message:

- **KQ-SFT** writes a question from the record. Click words to black them out; the attacker reruns after each click. The underlined words are the ones the remote model needs, so blacking them out makes the answer useless.
- **TopicGate** sends one short topic through the gate. The patient's details bounce off, and a writer that never sees the record turns the topic into a question.
- **Your own** takes a question typed live.

The Question switch (1, 2, 3) picks one of three paired examples. Each pair asks for the same knowledge twice: TopicGate's question from a topic of up to 8, 4 or 2 words, and KQ-SFT's question for the same need written from the record. Switching between KQ-SFT and TopicGate keeps the pair, and each KQ-SFT question keeps its own blacked-out words.

Keys: 1, 2 and 3 pick the mode; Enter sends.

## Placeholder data

The data is a placeholder until the experiment outputs are in. `meta.placeholder` and `meta.note` in `data/cases.json` record this; the page does not show it.

- The gallery is the public MedQA-USMLE test split (4 options), filtered to vignettes of at most 10 sentences: 969 records. The team's gallery has 968.
- Every message, topic, card tag, key term and "answer helps" flag was written for the demo. None comes from the models.
- The plaza shows 90 records chosen by `tools/precompute.mjs`: the attacker's top guesses for each saved message, the records most like the patient's, and a random fill. A record that the attacker ranks in its top three for a live message and that is not on the plaza takes the place of the least similar figure.
- The attacker is BGE-small (`Xenova/bge-small-en-v1.5`, int8), not the BGE-large attacker of the paper, so ranks differ from the reported linkage rates. BGE-large does not fit in a GitHub Pages site.

## Replacing the data

1. `data/gallery.json`: `[{ "id": "...", "text": "..." }]`, one entry per gallery record.
2. `data/cases.json`: one entry per case. The page shows the first case, or the one named in the address as `?case=<id>`.

   | Field | Meaning |
   |---|---|
   | `record_id` | The patient's record in the gallery |
   | `card.who`, `card.tags` | The patient card: who, and up to three short tags. These are also the details that bounce off the gate |
   | `examples[i].topicgate.w`, `.topic`, `.questions` | Words per topic, the topic, and the question TopicGate sends in pair `i` |
   | `examples[i].kq_sft.questions` | The question KQ-SFT sends for the same need |
   | `examples[i].kq_sft.key_terms` | Phrases of that question the remote model needs. Blacking out any word of one marks the answer as no longer helpful |
   | `answer_helps` | Whether the remote model's answer to that message helps the local model |
   | `source` | `"placeholder"` for hand-written content |

   Set `meta.placeholder` to `false` once everything comes from the experiments.
3. Re-embed the gallery, rerun the attacker on the saved messages and lay out the plaza:

   ```bash
   cd tools && npm install && node precompute.mjs
   ```

   This writes `data/gallery.f32` and `data/precomputed.json`. The saved results are used only when the attacker cannot load; blacking out words and typed messages need the live attacker.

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
| `data/` | Gallery, cases, gallery embeddings, saved attacker results and plaza layout |
| `models/Xenova/bge-small-en-v1.5/` | BGE-small ONNX model and tokenizer (MIT) |
| `vendor/` | transformers.js 4.3.2 and its ONNX Runtime WebAssembly files |
| `fonts/` | Atkinson Hyperlegible Next (SIL Open Font License) |
| `tools/precompute.mjs` | Embeds the gallery, runs the attacker on every saved message, places the plaza |
| `CLAUDE.md` | Rules a change to this repository must respect |

transformers.js 4.3.2 skips its local file check when `env.localModelPath` is a full URL, so `app.js` sets it to the relative path `models/`.

GitHub push protection flags a string in `vendor/transformers.min.js` as a Mistral AI API key. It is a false positive in the published library and was marked as one.

## Sources

- MedQA: Jin et al., What Disease Does This Patient Have? A Large-Scale Open Domain Question Answering Dataset from Medical Exams, Applied Sciences 2021; split from `GBaker/MedQA-USMLE-4-options` on Hugging Face.
- BGE: Xiao et al., C-Pack: Packaged Resources to Advance General Chinese Embedding, arXiv:2309.07597.
