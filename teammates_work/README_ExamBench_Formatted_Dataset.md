# ExamBench Dataset Formatting — Project README

**Last updated:** 4 November 2026  
**Source dataset:** [ExamBench (`169Pi/exambench`)](https://huggingface.co/datasets/169Pi/exambench)  
**Dataset split:** `train`  
**Records converted:** 10,000  
**Output schema:** 16 fields per record

---

## 1. Project overview

This task converted a selected set of 10,000 ExamBench question–answer records into a consistent structured format for use in the project's later LLM evaluation workflow.

The source is the ExamBench dataset hosted on Hugging Face:

- **Dataset name:** ExamBench
- **Dataset ID:** `169Pi/exambench`
- **Dataset URL:** <https://huggingface.co/datasets/169Pi/exambench>
- **Original source split:** `train`
- **Source fields described by the dataset card:** `prompt`, `complex_cot`, and `response`

The selected 10,000-row input extract already contained the normalized fields `id`, `question`, and `reference_answer`, along with source-position and selection metadata. The formatter mapped those records into the requested 16-field schema.

### Main outcome

- 10,000 records were read.
- 10,000 records were written.
- 10,000 unique record IDs were retained.
- No records were filtered or removed during formatting.
- Original IDs, question text, and reference-answer text were preserved.
- Each output record uses `source: "exambench"` and `language: "en"`.
- Subject labels were automatically inferred and are explicitly marked as inferred metadata.

This was a **formatting and metadata-mapping task**. It did not generate new questions or answers, paraphrase content, create perturbations, or perform a new factual audit.

---

## 2. Input file and provenance

The formatter was run on:

`exambench_selected_10000_input.csv`

The SHA-256 hash recorded for this input file is:

```text
b1678a17c25bae54b11d0b6ba2d6e2432e1a96a3a381d629131d2bab6bf56da3
```

This hash identifies the **10,000-row selected input extract used for this conversion**. It is not the hash of the complete upstream ExamBench dataset or of an upstream Hugging Face Parquet shard.

The original `id` was retained as the output `id` and recorded again as `source_details.original_id`. The source row position was retained as `source_record_index` in the metadata.

---

## 3. Output files

The conversion produced these files:

| File | Purpose | Recommended use |
|---|---|---|
| `exambench_formatted.jsonl` | One JSON object per line; nested fields remain JSON objects and arrays. | **Recommended for Python and LLM experiment pipelines.** |
| `exambench_formatted.csv` | Same 16 top-level fields in tabular form. Nested objects and arrays are JSON-encoded within their cells. | Manual inspection in spreadsheet software. |
| `formatting_report.json` | Conversion counts, subject distribution, subject-classification confidence counts, and input hash. | Reproducibility and validation. |
| `format_exambench_dataset.py` | Reusable script that performs the conversion. | Re-running the formatting process. |
| `README_ExamBench_Formatted_Dataset.md` | This documentation. | Handoff and project documentation. |

All output records use the same 16 top-level field names listed below.

---

## 4. Record schema and field mapping

| Field | Type / structure | How it was populated |
|---|---|---|
| `id` | String | Original ExamBench record ID, unchanged. Example: `EXB_DESC_000001`. |
| `source` | String | Constant value `exambench` for every record. |
| `subject` | String | Automatically inferred from the question and reference answer using deterministic keyword rules. This is a derived label, not a subject label supplied by ExamBench. |
| `language` | String | `en`. |
| `source_details` | Object | Dataset name and ID, original record ID and row index, original split, selection bucket, and source-field mapping. Unknown year, session, paper/set, and source revision values are `null`. |
| `question` | String | Original question text from the selected extract, preserved without rewriting. |
| `context` | String | Empty string because the selected input did not contain a separate context field. The question text was not duplicated here. |
| `subquestions` | Array | Clearly detectable subparts are represented here when the formatter can identify them. Otherwise an empty array is used. The original complete question remains in `question`. |
| `reference_answers` | Array of objects | One entry containing the original ExamBench `response` text, mapped from the selected extract's `reference_answer` field. The answer text is not rewritten. |
| `marking_scheme` | Object or `null` | `null`, because a separate marking scheme was not supplied in the selected input. |
| `marking_points` | Array | Empty array, because separate official marking points were not supplied in the selected input. No marking points were invented. |
| `source_locations` | Object | Dataset URL, source split, original row index, retrieval date, and the selected-input file hash. Page and question numbers are `null` because they were not supplied. |
| `group_ids` | Array | Empty array because no paper, shared-case, alternative-version, or duplicate-family identifiers were supplied in the selected input. |
| `reuse` | Object | Dataset license metadata and its evidence URL. The ExamBench dataset page declares Apache-2.0; use remains subject to the actual license terms and applicable notice/attribution requirements. |
| `checks` | Object | Records the formatting-only scope, whether original ID/question/answer were preserved, missing metadata, text repairs, and subject-classification method/confidence. |
| `status` | String | `ready` for all 10,000 records in this conversion output. See the status explanation below. |

### Source field mapping

The upstream ExamBench dataset card describes these source fields:

- `prompt`: competitive-exam question or problem statement.
- `complex_cot`: detailed reasoning/solution text.
- `response`: final answer with explanation.

For this selected input extract, the available normalized fields were `question` and `reference_answer`. They were mapped as follows:

- Output `question` ← selected-input `question` (normalized from ExamBench `prompt`).
- Output `reference_answers[0].text` ← selected-input `reference_answer` (normalized from ExamBench `response`).

The selected input did not contain a separate `complex_cot` column, so no separate `complex_cot` field was added to the output schema.

---

## 5. Automatic subject classification

The `subject` value was inferred automatically from words and phrases found in each record's question and reference answer. The formatter uses a deterministic, rule-based keyword approach; it is not a trained machine-learning classifier and it is not a human subject annotation.

The classifier records this information under `checks.subject_classification`:

- `method`: `rule_based_keyword_inference`
- `confidence`: `high`, `medium`, or `low`
- `matched_terms`: terms that contributed to the inferred subject
- `question_term_hits` and `answer_term_hits`: matching signals found in each text field
- `note`: explains that the subject is inferred and was not supplied by the source dataset

### Classification confidence summary

| Confidence | Records |
|---|---:|
| High | 338 |
| Medium | 4,669 |
| Low | 4,993 |
| **Total** | **10,000** |

### Subject distribution

| Subject | Records |
|---|---:|
| Agriculture & Horticulture | 331 |
| Architecture & Art History | 197 |
| Biology & Life Sciences | 1,160 |
| Business & Management | 168 |
| Chemical Engineering | 166 |
| Chemistry | 855 |
| Civil Engineering | 173 |
| Computer Science | 145 |
| Economics & Finance | 545 |
| Education | 123 |
| Electrical & Electronics Engineering | 247 |
| English & Linguistics | 42 |
| Environmental Science | 345 |
| General Studies / Interdisciplinary | 932 |
| Geography | 51 |
| History | 581 |
| Law | 226 |
| Literature | 65 |
| Materials Science & Metallurgy | 182 |
| Mathematics | 562 |
| Mechanical Engineering | 224 |
| Medicine & Health Sciences | 801 |
| Philosophy & Ethics | 274 |
| Physics | 754 |
| Political Science & Public Administration | 407 |
| Psychology | 178 |
| Sociology | 266 |
| **Total** | **10,000** |

Low-confidence labels should be treated as best-fit classifications. Review them before using the subject field for subject-specific statistical conclusions.

---

## 6. Original split and selection bucket

The output records preserve `source_details.original_split: "train"`, which is the split identified by the upstream ExamBench dataset.

The selected input also contains `source_bucket`. This is retained separately as `source_details.selection_bucket`. It describes a selection stratum used when preparing the 10,000-row extract. It is **not** the original dataset split and it is **not** the final train/validation/test split for the LLM experiment.

No final experiment split was created during this formatting task.

---

## 7. Missing metadata and handling rules

The selected 10,000-row input did not provide separate values for several fields requested in the output schema. The formatter therefore used `null` or empty arrays/strings as appropriate rather than inventing information.

Examples:

- `year`, `session`, `paper_or_set`, and `source_version_or_revision`: `null`.
- `context`: empty string when no separate context field was supplied.
- `marking_scheme`: `null`.
- `marking_points`: `[]`.
- `group_ids`: `[]`.
- `source_locations.page_number` and `question_number`: `null`.

The original question and reference answer remain preserved in their dedicated fields.

---

## 8. Meaning of `status: "ready"`

All 10,000 formatted records have `status: "ready"` in the generated output.

For this conversion, `ready` indicates that the record was successfully mapped into the requested schema and that the required record identity, question, reference answer, source identity, and dataset-level reuse metadata were populated or resolved from the selected source metadata.

It does **not** mean that this formatting script independently fact-checked the question or answer, performed a new expert review, or verified every inferred subject label. The script records that no new factual audit was part of this formatting-only task.

---

## 9. Validation results

The conversion report records the following results:

| Validation | Result |
|---|---:|
| Input records read | 10,000 |
| Output records written | 10,000 |
| Unique IDs | 10,000 |
| `status: ready` | 10,000 |
| Records removed by the formatter | 0 |
| Original ID/question/reference-answer rewriting | None |

The report also records the input SHA-256, subject counts, and classification confidence counts.

---

## 10. How to reproduce the conversion

### Requirements

- Python 3.10 or later is recommended.
- No third-party Python packages are required; the script uses the Python standard library.

### Files required in one folder

```text
project_folder/
├── format_exambench_dataset.py
├── exambench_selected_10000_input.csv
└── README_ExamBench_Formatted_Dataset.md
```

### Run the script

From a terminal opened in `project_folder`, run:

```bash
python format_exambench_dataset.py \
  --input exambench_selected_10000_input.csv \
  --out-dir exambench_formatted \
  --date 2026-11-04
```

The script creates the output directory if it does not already exist and writes the JSONL, CSV, and formatting report into it.

To see available command-line options:

```bash
python format_exambench_dataset.py --help
```

---

## 11. Recommended file for later experiments

Use `exambench_formatted.jsonl` as the primary input for Python-based experiments. JSONL keeps nested objects and arrays as structured data, making it easier to access fields such as:

- `record["id"]`
- `record["subject"]`
- `record["question"]`
- `record["reference_answers"][0]["text"]`
- `record["source_details"]["original_split"]`

Use `exambench_formatted.csv` for spreadsheet inspection. When reading CSV, remember that nested fields are stored as JSON-encoded strings inside cells and may need `json.loads()` after loading.

The original question and reference-answer text should be treated as the source content. Any later paraphrasing, prompt perturbation, experiment split assignment, model inference, or evaluation should be carried out as a separate stage and saved separately from this formatted source dataset.

---

## 12. Source and license references

- **ExamBench dataset page:** <https://huggingface.co/datasets/169Pi/exambench>
- **Dataset card / structure:** <https://huggingface.co/datasets/169Pi/exambench/blob/main/README.md>
- **License declared on the dataset page:** Apache-2.0

The dataset page identifies the upstream fields as `prompt`, `complex_cot`, and `response`, identifies the `train` split, and declares Apache-2.0. Anyone redistributing or reusing the dataset should consult the current source page and the license text, and comply with applicable license notices and attribution requirements.
