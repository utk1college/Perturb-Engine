# Brief: rebuild the Stack Exchange track from the official dump (v3)

Written 2026-11-10 by the planning session for `human-exam-collect`. All earlier briefs still apply
(the hard rules, `python -I`, no LLM, no text edits beyond the documented deterministic cuts, no commits or push, never CBSE).

## 0. Why, and the owner's approval

- The HF mirror `HuggingFaceH4/stack-exchange-preferences` attaches accepted answers to the wrong question. I checked this in its raw parquet files:
  - "accepted" answer ids are smaller than the question id (e.g. law q60220 has accepted a60218, stats q10213 has a10216);
  - the same answer appears under neighbouring qids, so 16–23% of the kept items per site have an answer that is also attached to another question;
  - mismatches still occur at question–key cosine 0.3.
  A cosine threshold cannot fix this.
- Owner, after choosing the official dump: "Option 1, execute in the most efficient manner, possible?". That approves this download, by name, for the files in §1.
- **Stop using the HF mirror for any new output.** Keep its raw files and hashes for provenance; don't delete them.

## 1. Source (verified 2026-11-10 by the planning session)

- archive.org item `stackexchange` (https://archive.org/details/stackexchange). Its files are dated 2024-04-01 to 2024-04-07, so this is the
  **2024-03-31 release, the last one made before Stack Exchange's mid-2024 LLM restrictions**.
- The item description says CC BY-SA 4.0 and lists the attribution requirements: name the source site, link to the question, show the author names and link each one to its profile.
  Quote this in `sources.csv`, and store `license.txt` and `readme.txt` from the item alongside it.
- Download **only these 42 archives** (about 8.8 GB in total; math alone is 3.6 GB). Use `<site>.stackexchange.com.7z` for: physics chemistry biology history economics philosophy
  linguistics earthscience astronomy politics law cs cstheory softwareengineering math matheducators cogsci hsm stats datascience ai crypto scicomp
  quantumcomputing computergraphics networkengineering security cseducators electronics engineering robotics materials dsp health bioinformatics
  space aviation quant or skeptics sustainability, plus `mathoverflow.net.7z`. Never download the meta sites or Stack Overflow.
- E: has about 26 GB free, so **never extract an XML to disk**. Details in §2.

## 2. Efficient pipeline

1. **Download** with `https://archive.org/download/stackexchange/<file>`. Run 3 in parallel, resume with HTTP Range, use the generic User-Agent,
   and save into `data/human_exam_raw/se_dump/`. Check each file's **MD5/SHA-1 against `https://archive.org/metadata/stackexchange`** and record
   its SHA-256. Start the small sites first, so parsing can begin while math, electronics, physics, stats and mathoverflow are still downloading.
2. **Stream-parse** with the installed 7-Zip: `"C:\Program Files\7-Zip\7z.exe" x -so <file> Posts.xml` piped into `xml.etree.ElementTree.iterparse`,
   calling `elem.clear()` on each element. Do the same for `Users.xml`, keeping only `Id` and `DisplayName`. Run it as a subprocess from your own script; don't run anything that came in the archive.
   Write a compact per-site JSONL to `data/human_exam_raw/se_dump_parsed/`. A question row holds Id, Title, Body, Tags, Score, AcceptedAnswerId, ClosedDate, CreationDate
   and OwnerUserId. An answer row holds Id, ParentId, Body, Score, OwnerUserId/OwnerDisplayName and CreationDate. Use a pool of 2–3 sites at a time (CPU bound).
3. **Pairing (exact):** the key is the answer whose `Id == question.AcceptedAnswerId`. Assert that it has `ParentId == question.Id`; if it doesn't, drop it as `D_PAIRING`
   (should be 0). Keep only answers with Score ≥ 2.
4. **Question text = Title + "\n\n" + Body**, so add a `title` field as well. Drop questions that have a `ClosedDate` (`D_CLOSED`: duplicates or off-topic).
5. Run the same `s7` filters (CONCEPT, BAD_Q, img/video, the 1,500 candidate cap per site by score), then the same `finalize.py` Track B filters,
   including the v2.1 `D_THREAD` extension. `D_NOQUESTION` now passes if the title **or** the body contains "?".
6. **Embeddings only where needed:** compute the question–key cosine and the ExamBench decontamination only for items that pass every other filter
   **and** rank within the top 1.5× the cap of their cap group. The reserve beyond that gets no embeddings (mark `qk_cosine = null`).
   Reuse `emb_cache.npz` by text hash. This keeps the CPU embedding time to roughly a quarter of the last run.
7. Run the mismatch check as before, listing the 40 lowest question–key cosines in `diagnostics.txt` with excerpts. With exact pairing, I expect only a few. Drop only items
   that are clearly mismatched (`D_MISMATCH`, with a note per id).

## 3. Record fields for Stack Exchange items

- Use `source = "stackexchange"`, the same ids (`se_<site>_<qid>`), and `source_details`: `url` (the question URL), `answer_url`, `answer_id`, `answer_score` (raw score),
  `answer_accepted = true`, `answer_author`, `answer_author_url` (`https://<site>/users/<id>`), `question_author_url`, `dump = "archive.org stackexchange 2024-03-31"`,
  `file_sha256`, `year`.
- Licence string: "CC BY-SA 4.0 (Stack Exchange Network; attribution: site, question link, author names and profile links)".
- Ranking within a cap group: raw answer score descending, then answer length nearest 200 words, then id.

## 4. Splits, audit and documentation

- MedQuAD and Track A are unchanged; reuse them as they are.
- Pinned splits: a Stack Exchange id that existed in v1/v2 keeps its split if it's selected again. New ids get split fresh. No group crosses dev and test.
- Audit sample: 200 rows. Keep the existing ids where they're still in test, and refill the rest the same way. Add the `title` column to the CSV.
- Update `DATASHEET.md` with the source change, its reason (the mirror pairing defect and the evidence above), the new drop reasons (`D_PAIRING`, `D_CLOSED`, score ≥ 2) and the dump date.
  Also update `croissant.json`, `FINAL_REPORT.md`, counts, the manifest and `collect/README.md`. Remove the "HF mirror" wording from everything that describes v3.

## 5. Done when

All of these are true: the outputs exist, a rerun gives identical hashes, `D_PAIRING` is 0 (or explained), no group crosses splits, the Track A and MedQuAD items are identical to v2.1,
and the 40-lowest-cosine list has been checked by eye. Then report the counts per cap group (v2.1 → v3), download and parse times, the
`D_MISMATCH` count, and 5 kept Stack Exchange samples with their titles.
