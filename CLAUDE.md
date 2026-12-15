# TopicGate demo: project rules

Rules for anyone, person or coding agent, who changes this repository. `README.md` describes what the page does and how to run it; this file says what a change must respect.

## What this is

The live demo for the CS 571 final presentation on TopicGate. It runs for 2 to 3 minutes inside a 14-minute talk, on a projector, driven by one presenter while the class watches and calls out suggestions. Course rule: the demo must be a real interactive interface, not a recording and not a run over the test set.

The demo makes one point: the message TopicGate sends cannot be linked back to the record it came from, and editing a record-specific question cannot get there. Accuracy belongs to the slides.

## Design

- **No blocks of text.** The audience does not read paragraphs from the back of a room. A record appears as a card with who the patient is and at most three short tags, never as its full text. The one sentence on screen is the message being sent.
- **Animation carries the story.** Every action of the presenter is answered by motion in the scene: the message flies, the searchlight sweeps, the records light up, the gate lets a topic through, the remote LLM's face reacts, the answer flies back. A change that adds a result must show it in the scene, not as a new text panel or table.
- **The remote LLM is the curious party.** One robot both answers the question and searches the plaza, which stands for the patients whose records it could already have. The patient stands on the plaza among them; the team chose this over a separate device column, which left the plaza too crowded.
- **The remote LLM's face is the verdict.** Devil at rank 1, thinking up to rank 20, dizzy beyond that. Keep these thresholds unless the team changes them.
- **It plays like a game.** The audience can try to win: black out words and see whether the patient stays hidden. There is no free-text mode: medical terms are too slow to type live in class (the team removed "Your own").
- **KQ-SFT and TopicGate are compared pair by pair.** Every case has paired examples: the same knowledge need written once by TopicGate (from a topic) and once by KQ-SFT (from the record). Both modes use the same Question switch, so the audience compares like with like. Never give one method an example the other lacks.
- **Graphics are drawn in code** on the canvas in `app.js`. No image assets.
- **The plaza shows about 90 figures** (`meta.crowd_size`), not the whole gallery. The attacker still ranks all records, and the rank on screen is the rank among all of them.
- **The bottom panel keeps one height** across modes, questions and topics, so the plaza does not jump. Check it after any change to the panel's content.
- **One accent per meaning.** Violet is TopicGate and the patient, yellow is the searchlight and an answer too vague to help, red means found, green means the answer helps. Keep these fixed.
- **Projector first.** Each state fits one screen with no scrolling at 1920 x 1080 and at 1280 x 720. Text is sized in `rem`; the root size scales with the screen.
- **Interface text is English**, sentence case, in plain words a classmate outside the project understands.

## Data and numbers

- When sources disagree on a number, the final presentation deck wins.
- Nothing on screen is typed in by hand as a result: ranks come from the attacker, live in the browser or from `data/precomputed.json` when it cannot load.
- While any content is not from the team's experiments, `meta.placeholder` stays `true` in `data/cases.json` and each hand-written message keeps `"source": "placeholder"`. The page itself shows no placeholder tag (the team's choice); the presenter says it when it matters.
- After any change to `data/gallery.json` or `data/cases.json`, rerun `tools/precompute.mjs` and check each case in the browser. The in-browser attacker is BGE-small, which links some messages that the deck's BGE-large attacker does not, so a case from the deck may not hold here.
- `key_terms` and `answer_helps` in `data/cases.json` are written by hand: the page cannot compute whether the remote model's answer still helps.

## Technical constraints

- A static site on GitHub Pages, published from the root of `main`. No build step, no backend, no network requests to other hosts: the model, the library and the font are in the repository, so the page works offline.
- The attacker is `Xenova/bge-small-en-v1.5` (int8) running in the browser through the vendored transformers.js. BGE-large does not fit in a Pages site.
- `vendor/` and `models/` are published files, unmodified. Do not edit them.
- No file above 100 MB (GitHub's limit).

## Before publishing a change

1. Serve the folder (`python3 -m http.server 8000`) and run every mode in a browser: all three question pairs in KQ-SFT (with words blacked out) and in TopicGate.
2. Check that the browser console shows no errors and that nothing scrolls at 1920 x 1080 and 1280 x 720.
3. Check the page with the attacker unavailable: the saved results must still play.
4. Remove temporary test files, then update `README.md` if the behaviour or the data format changed.

## Writing

- Markdown files and code comments are in English.
- Code is written for the documented data format. No fallbacks for fields that the format requires.
