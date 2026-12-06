# Academic Style Transfer Using Local Large Language Models

## 1. Problem Definition

The objective of this study is to transform casual English paragraphs into formal academic English while preserving their original meaning, technical terminology, and factual information. The main challenge is to change the style without adding or losing information.

## 2. Dataset and Data Preparation

The validation split of `casual_formal_paragraph_pair_ACL40k` from the Hugging Face dataset `Changyeli03/NLPFINALHF` was used in this study. The dataset contains 4,000 pairs of casual and formal academic English paragraphs.

Initially, both texts in each pair were restricted to a length of 30–100 words. Samples containing URLs, LLM-style introductory expressions, mathematical symbols, table and figure references, and Markdown expressions were subsequently filtered using regular expressions (Regex). Following these operations, 1,384 text pairs remained.

The remaining samples were reviewed with AI assistance in terms of semantic equivalence, stylistic differences, preservation of technical information, and textual completeness. Twenty development samples were selected for model and prompt selection and additional experiments, while 100 separate test samples were selected for final performance evaluation.

Despite automated filtering, some plural table references, conversational introductory expressions, and mathematical symbols remained in the dataset. The selected samples were not modified afterward, and this was considered a limitation of the data preparation process.

## 3. Methodology

Llama 3.1 8B and Gemma3 4B were executed locally through Ollama. An initial prompt (V1) requested a formal academic rewrite that preserved meaning, technical information and factual content. Because excessive modifications and information loss were observed in some outputs, Prompt V2 was developed with additional instructions on wording, sentence order and conciseness.

**Prompt V2 (system message):** "You are an academic editor. Rewrite the user's text in a formal academic style. Keep the same meaning. Do not add or remove information. Keep numbers, names and citations unchanged. Stay close to the original wording and sentence order, change only what is needed for a formal style, and be concise. Output only the rewritten text, with no introduction or explanation."

Both prompts were evaluated with both models on the 20 development samples (temperature = 0.1).

| Model | Prompt | BLEU | METEOR | chrF | s/sample |
|---|---|---:|---:|---:|---:|
| Copy baseline | – | **22.2** | **54.2** | 52.0 | – |
| Llama 3.1 8B | V1 | 16.3 | 47.3 | 51.6 | 14.0 |
| Llama 3.1 8B | V2 | 19.2 | 49.2 | 52.3 | 12.1 |
| Gemma3 4B | V1 | 19.1 | 47.5 | 53.0 | 9.2 |
| Gemma3 4B | V2 | 20.4 | 48.1 | **53.7** | **6.0** |

With V2, all three metrics and the generation time were improved for both models. Gemma3 4B was selected for its higher BLEU and chrF scores and approximately twofold speed, although a higher METEOR score was obtained by Llama with V2. The copy baseline (the casual input left unchanged) exceeded every model configuration in BLEU and METEOR.

The selected configuration (Gemma3 4B, V2) was then evaluated on the 100 test samples at temperatures of 0.1, 0.7 and 1.2, with all other parameters held constant. BERTScore was added as a complementary metric for the test set.

**Generation parameters:** seed = 42, num_ctx = 4096, num_predict = 300, top_p = 0.9, top_k = 40, repeat_penalty = 1.1.

**Metrics (scale 0–100):**

| Metric | Library / Setting |
|---|---|
| BLEU (corpus) | sacrebleu 2.6.0, `nrefs:1\|case:mixed\|eff:no\|tok:13a\|smooth:exp\|version:2.6.0` |
| chrF (corpus) | sacrebleu 2.6.0, `nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:0\|space:no\|version:2.6.0` |
| METEOR | NLTK 3.10.4, mean of sentence-level scores ×100 |
| BERTScore F1 | bert-score 0.3.13, local `FacebookAI/roberta-large`, layer 17, no IDF, no baseline rescaling; hash `roberta-large_L17_no-idf_version=0.3.12(hug_trans=5.26.0)`† |

†The installed package is bert-score 0.3.13; its internal version string, which is written into the hash, still reads 0.3.12.

## 4. Temperature Study

| Temperature | BLEU | METEOR | chrF | BERTScore F1 | s/sample | Words/output |
|---|---:|---:|---:|---:|---:|---:|
| 0.1 | 20.45 | 47.01 | 53.67 | 92.58 | 6.8 | 56.3 |
| 0.7 | 20.02 | 46.80 | 53.48 | 92.57 | 5.8 | 55.8 |
| 1.2 | 20.01 | 46.42 | 53.35 | 92.47 | 5.7 | 55.9 |
| Copy baseline | **24.62** | **55.40** | **54.54** | **93.40** | – | 63.8 |

![Temperature effect on evaluation metrics](results/temperature_effect.png)

*Figure 1. Effect of temperature on BLEU, METEOR, chrF and BERTScore F1 (test set, n = 100). The vertical axis ranges differ between panels.*

Increasing temperature resulted in a consistent but limited decline in evaluation scores. Between temperature values of 0.1 and 1.2, BLEU decreased by 0.44, METEOR by 0.59, chrF by 0.32, and BERTScore by 0.11 points. No statistical significance test was conducted.

The copy baseline was ranked highest by all four metrics. At temperature = 0.1, it was outperformed by the model in only 29 (BLEU), 18 (METEOR), 47 (chrF) and 22 (BERTScore) of the 100 samples.

Although aggregate metric scores remained relatively stable, the generated texts changed considerably. Only 8 outputs were identical between temperatures 0.1 and 0.7, and only 3 outputs were identical between temperatures 0.1 and 1.2.

Repeated experiments on five test samples produced identical outputs when the same seed was used. Different seeds produced greater output diversity, particularly at higher temperatures (on average 1.8, 2.8 and 3.0 distinct outputs from three seeds at 0.1, 0.7 and 1.2). Based on the observed metric scores and output variability, temperature = 0.1 was considered the preferred configuration for this task.

## 5. Metric Disagreement Analysis

Five test outputs generated at temperature = 0.1 were examined for meaning preservation, formality, completeness, technical accuracy and fluency, and each was assigned a preliminary quality rating.

| ID | BLEU | METEOR | chrF | BERTScore | Preliminary quality (1–5)* | Observation |
|---|---:|---:|---:|---:|---:|---|
| 665 | 1.8 | 22.3 | 32.3 | 86.33 | 4 | Meaning largely preserved despite very low scores; the list marker "2)" was dropped. |
| 886 | 2.3 | 23.1 | 38.0 | 91.32 | 4 | Different lexical choices and a minor addition ("and complex"). |
| 176 | 2.1 | 26.6 | 37.9 | 89.34 | 2 | The metric name "Bleu" was incorrectly changed to "Blue". |
| 362 | 56.9 | 79.6 | 75.0 | 96.42 | 4 | High scores despite "and" becoming "&" in a citation. |
| 2757 | 20.0 | 40.9 | 56.6 | 91.70 | 3 | A reasoning step and the word "simple" were lost, yet chrF is above average. |

*\*Single-assessor ratings, drafted with AI assistance; they have not yet been independently verified.*

For sample 665, quotation mark normalization alone increased BLEU from 1.8 to 12.2 and METEOR from 22.3 to 51.7. In contrast, correcting the technical terminology error in sample 176 increased BLEU only from 2.1 to 2.2. These findings suggest that lexical evaluation metrics can be more sensitive to formatting differences than to critical technical errors. Over the whole test set, converting curly quotes (present in 23 outputs and no reference) to straight quotes raised BLEU from 20.45 to 21.05, more than the difference between temperatures.

### BERTScore Analysis

Different assessments were provided by BERTScore at the sample level. Spearman rank correlations between BERTScore and BLEU, METEOR, and chrF were 0.65, 0.75, and 0.68, respectively.

| Sample ID | BLEU percentile | chrF percentile | BERTScore percentile |
|---|---:|---:|---:|
| 665 | 1 | 1 | 0 |
| 886 | 3 | 4 | 20 |
| 176 | 2 | 3 | 4 |
| 362 | 99 | 99 | 99 |
| 2757 | 56 | 62 | 29 |

Lower percentile ranks indicate lower relative evaluations among the 100 test outputs.

A more favorable relative rank was assigned by BERTScore to sample 886, which differed substantially in wording, and a lower one to sample 2757, which had lost information. However, sample 665 was ranked lowest of all outputs, and the citation change in sample 362 was not penalized. Approximately 80% of the values lay between 90.3 and 94.7, so that small score differences could change ranks considerably.

## 6. Defense Questions and Additional Experiments

**A1 – Code line analysis.** The sentence "Output only the rewritten text, with no introduction or explanation." was selected from the AI-assisted Prompt V2. It is intended to keep introductions and explanations out of the scored output. It was removed, and the first five development samples were regenerated (Gemma3 4B, temperature 0.1, seed 42) and compared with the saved V2 outputs. No introduction or explanation appeared in any output, although the wording of all five changed. A paragraph break in sample 681 and the marker "(3)" in sample 1269, both lost with the sentence present, were kept without it. BLEU changed from 22.19 to 23.81, METEOR from 51.19 to 50.85, chrF from 56.07 to 55.71 and mean length from 64.2 to 65.6 words. A protective effect of the sentence was therefore not demonstrated, but five samples are too few to show that it is unnecessary.

**A2 – AI suggestion not used.** DeepSeek-R1 8B had been suggested by an AI assistant but was not used in the experiments, because the task does not require complex reasoning and longer generation times were expected from a reasoning model.

**A3 – Surprising result.** Unchanged inputs were scored against the references as a control. They unexpectedly outperformed the model on all four metrics (Section 4). A likely explanation is that the references stay close to the inputs, so that extensive rewriting is penalized.

**A4 – BLEU and chrF disagreement.** Outputs of Llama and Gemma3 (V2) were compared on development sample 1269. The final sentence was omitted by Llama, yet its BLEU score was higher than that of Gemma3 (28.1 vs. 21.8), whereas chrF gave the opposite ranking (50.8 vs. 56.4). A probable reason is that exact word sequences are rewarded by BLEU, while chrF counts character n-grams and weights recall more heavily, which makes missing text more costly.

**B5 – BERTScore.** Contextual token embeddings of each output and reference were matched by cosine similarity. Credit for different wording was thereby possible, but formatting and citation errors were not judged reliably (Section 5). It was therefore treated as a complement to the lexical metrics and not as a replacement for human judgment.

**C1 – Effect of temperature.** The same inputs were generated at three temperatures (Section 4). Higher temperatures make less probable tokens more likely to be sampled, which explains the greater output diversity. For this meaning-preserving task, no benefit from this diversity was reflected in the scores.

**D1 – Information loss.** Outputs were compared with their source texts. A whole sentence was lost in sample 1269, and a reasoning step in sample 2757. Since neither loss could be identified from an aggregate score, completeness has to be checked separately.

**E2 – Batch processing.** Five development paragraphs were processed individually and within a single prompt (Gemma3 4B, V2, num_predict = 1500). BLEU was 22.19 individually and 23.88 in a single prompt; total time was 41.1 s and 40.3 s. All five outputs were correctly aligned with their references. The timing difference is insufficient to establish a speed advantage.

**F1 – Few-shot prompting.** Three development examples were added to the prompt, and zero-shot and few-shot generation were compared on the remaining 17 samples. BLEU rose from 19.9 to 24.0, METEOR from 47.3 to 51.6 and chrF from 53.1 to 54.3, while the average time rose from 7.4 to 9.2 s. The gain may partly reflect imitation of the reference style: "we" occurred 5 times in zero-shot outputs, 10 times in few-shot outputs and 12 times in the references. The test study remained zero-shot.

**G1 – Model size.** `qwen3:4b-q4_K_M` and `qwen3:8b` were compared on the 20 development samples (V2, temperature = 0.1, seed 42, thinking mode disabled).

| Model | BLEU | METEOR | chrF | s/sample |
|---|---:|---:|---:|---:|
| Qwen3 4B | 24.08 | 56.76 | 55.70 | 8.1 |
| Qwen3 8B | 25.01 | 56.52 | 56.31 | 14.4 |

With the 8B model, 0.9 BLEU and 0.6 chrF points were gained (METEOR −0.24) at about 1.8 times the generation time; on 20 samples this is not a clear advantage. Both Qwen3 models scored above the development copy baseline and Gemma3 4B (Section 3). This cross-family comparison is limited: the Qwen3 runs were made after model selection, in a later session and with the thinking option explicitly disabled; the prompt had been developed on Llama and Gemma3 outputs; generation times were not measured under controlled, identical conditions; and neither the test set nor BERTScore was used. The test study therefore remained based on Gemma3 4B.

## 7. Limitations and Conclusion

Only one reference is available per input, some references contain errors, and some unwanted items remain in the data. Prompt and model choices were based on 20 development samples, the additional experiments on 5–20 samples, and no significance test was conducted. Scores were affected by quotation mark style alone. The quality ratings are preliminary (Section 5).

The generated texts were changed considerably by temperature, but the scores only slightly; 0.1 was therefore preferred. Because the copy baseline was not surpassed, the metrics should be read as similarity to a single reference rather than as success of the style transfer, and human evaluation remains necessary.

## 8. Reproducibility

Code, data and saved runs (configuration, outputs and scores) are available at https://github.com/rabiaavc/llm-paraphrasing. Generation parameters and metric settings are listed in Section 3. Seed 42 was used; seeds 1 and 2 were added in the determinism experiment.

**Environment:** Apple M4 MacBook Air (24 GB RAM), Python 3.12.10, Ollama 0.40.17, ollama client 0.6.5, torch 2.15.0, transformers 5.26.0.

| Ollama tag | ID | Quantization |
|---|---|---|
| `gemma3:4b` | 68ceab7e468a | Q4_K_M |
| `llama3.1:8b-instruct-q4_K_M` | 46e0c10c039e | Q4_K_M |
| `qwen3:4b-q4_K_M` | 2bfd38a7daaf | Q4_K_M |
| `qwen3:8b` | 500a1f067a9f | Q4_K_M |
