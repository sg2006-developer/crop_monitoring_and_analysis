# Interview notes: Crop Health Monitoring & Advisory System

## 30-second pitch

"It's a crop health advisor. You give it seven soil and weather readings for a field: N, P, K, temperature, humidity, pH and rainfall. It tells you which readings stress your crop and how badly, and gives advice taken from agronomy guidelines, with the source cited. It started as a hackathon project on IBM Granite and Langflow, but that version depended on four cloud services and couldn't be measured. I rebuilt the same agent pipeline in plain Python: statistical stress detection, a crop suitability classifier with 99.5 % held-out accuracy, and BM25 retrieval with a measured hit@3. It runs offline behind FastAPI and Streamlit, an LLM is an optional plug-in, and it has 64 tests and a Docker image."

## Architecture walkthrough

1. **Input**: `POST /analyze {crop, readings}`. Pydantic checks physical ranges (pH 0–14, humidity 0–100) and returns 422 for bad input.
2. **Data analysis + risk detection** (`stress.py`): compares each reading with the crop's 5th–95th percentile band, which is learned from the training split. Each out-of-band reading becomes a `Flag` (condition, severity, stress type), and a penalty table turns the flags into a 0–100 health score.
3. **Suitability model** (`model.py`): Gaussian NB, chosen over RF, LR and kNN by 5-fold CV. It gives P(chosen crop) and the top-3 alternatives.
4. **Retrieval** (`retriever.py`): BM25 over 36 Markdown sections, with synonym expansion on the query. For flags, the search is restricted to that condition's document.
5. **Generation** (`llm.py`): an extractive template by default. OpenAI-compatible or Langflow if configured, with automatic fallback.
6. **Orchestrator** (`advisor.py`): one class used by both the API and the UI. The model and index load lazily and stay in memory, warmed up in FastAPI's lifespan hook.

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Rebuild the Langflow agents as plain Python | The project becomes testable, runs offline, and needs no accounts to demo | Loses Langflow's visual editor |
| Percentile bands rather than a learned "stress" model | No stress labels exist in the data. Bands are explainable ("N is 35, healthy is 60–98") | They are only as good as the data. They are statistical bounds, not agronomic ones |
| Deviation measured in units of max(IQR, band/4) | Puts all 7 features on one scale. Using the larger value stops tiny-IQR features from blowing up | The thresholds 0.5/1.5 and penalties 8/18/30 are hand-set, not fitted to yield |
| Model selection by CV macro-F1 on the training split only, test scored once | Avoids picking the model on the test set | 5 folds × 4 models takes a few seconds, which is fine |
| Healthy bands built from the training split only | The test split stays truly unseen | Slightly less data for the bands |
| BM25 rather than embeddings | 36 chunks, millisecond latency, no model download, deterministic | Misses paraphrases. Fixed partly with a synonym map |
| Restrict flag retrieval to that condition's document | Stops "excess water" from retrieving cotton advice (it did before the fix) | Needs a mapping from condition to document |
| Extractive answers by default | Can't hallucinate a dose. Works without a key | Less fluent than an LLM |
| LLM fallback rather than an error | The demo never breaks, and the failure reason is still returned | You must check `provider` to know which one answered |
| Train inside the Docker build | Containers start ready, and the build is reproducible | Rebuilding the image retrains, which takes about 3 s |

## Measured metrics (seed 42; `reports/*.json`)

- Dataset: 2,200 rows, 22 crops, 7 features. Split 1,760 train / 440 test, stratified.
- 5-fold CV macro-F1: GaussianNB 0.9949, RandomForest 0.9943, LogisticRegression 0.9678, kNN 0.9650.
- Held-out test: **accuracy 0.9955, macro-F1 0.9954**. Weakest classes: rice 0.947, jute 0.952.
- Test set with 10 %-of-std Gaussian noise: **0.9841** accuracy.
- Retrieval on 32 hand-labelled queries: BM25 hit@1 0.781, hit@3 0.938, MRR 0.870. With synonym expansion: **hit@1 0.875, hit@3 1.000, MRR 0.938**. BM25 takes about 0.04 ms per query.
- API container: about 140 MB RAM after warm-up.

Be upfront about this: the synonyms were written after I looked at the misses, on the same 32 queries, so that gain is optimistic.

## Likely questions and answers

**Q: 99.5 % accuracy sounds too good. Is it real?**
It's real on this dataset, measured on a held-out split with no tuning on it. But the dataset is very clean: 100 rows per crop, tight, roughly Gaussian clusters, and it's widely thought to be partly synthetic. That's also why Naive Bayes wins: its assumption (features are Gaussian within each class) nearly holds here. I wouldn't expect this on real farm data. That's why I also report accuracy under sensor noise and call out the weakest classes.

**Q: Why did Naive Bayes beat Random Forest?**
Each crop's measurements form compact, bell-shaped clusters, which is exactly NB's model. The gap is tiny (0.9949 vs 0.9943, inside one standard deviation), so in practice they're tied. I'd keep NB because it's simpler, faster and gives smoother probabilities. RF would probably cope better with real, messy data.

**Q: How does the stress detection work without stress labels?**
It's anomaly detection relative to each crop. For each crop and feature I take the 5th–95th percentile band. Anything outside it is flagged, and its distance is measured in units of the crop's spread. It's transparent and needs no labels. The weakness is that it encodes "unusual for this dataset", not "harmful to the plant". With yield data I'd fit the thresholds and penalties properly, for example by regressing yield loss on the deviations.

**Q: Why not use embeddings or a vector database, like the original?**
With 36 chunks, a vector DB is overkill. BM25 is instant, needs no model download, and is deterministic, which makes testing easy. Its weakness is vocabulary mismatch ("burnt edges" vs "scorch"). I measured that, fixed part of it with query expansion, and listed a hybrid of BM25 and small embeddings as future work, to be checked on a held-out question set.

**Q: How do you stop the LLM from hallucinating fertiliser advice?**
By default there is no LLM. The answer is extracted sentences with citations. When an LLM is turned on, the system prompt says to answer only from the numbered passages, cite them, and say when the context doesn't cover the question. The sources are always returned with the answer, so the UI can show them. There's also a fixed disclaimer pointing to a soil test or the extension office.

**Q: What happens if the LLM provider is down?**
`generate()` catches the exception, logs it, and returns the extractive answer with `provider: "template"` and a `fallback_reason`. Tests cover success, network failure, a missing URL and an unknown provider, all with mocked HTTP.

**Q: How is the pipeline reproducible?**
Fixed seed (42) for the split, the CV folds, the RF and the noise test. Dependencies are pinned and locked with uv. `make train` and `make eval` regenerate the JSON reports, and a test asserts that two training runs give identical metrics.

**Q: How would you scale this?**
The API is stateless, and the model and index (about 1 MB) load once per worker, so you scale horizontally behind a load balancer. For a much bigger knowledge base I'd move to a proper index (BM25 in OpenSearch, or pgvector for hybrid search). For many sensors I'd put readings in a time-series DB and run batch analysis with alerts.

**Q: What would you do with real IoT data?**
Recalibrate the bands per region and season, add soil moisture, and use a time window rather than a single snapshot, so stress is detected as a trend (forecasting with LSTM/GRU or gradient boosting). I'd also add NDVI from Sentinel-2 as an independent signal of plant health.

**Q: What was the hardest bug?**
Advice for "excess water" on coffee came back as a cotton paragraph, because the cotton section mentions waterlogging and drainage. I fixed it by mapping each condition to its guideline document and restricting the search to it. There's now a test that checks every condition maps to an existing document and that the actions cite the right one.

## What I'd improve next

1. A held-out set of real farmer questions, then hybrid BM25 + embedding retrieval, compared on it
2. Fit the severity thresholds and penalties against yield outcomes rather than setting them by hand
3. Ingest official ICAR/FAO documents, reusing the PDF chunker from `legacy/`
4. Time-series input, alerts, multi-language output (Kannada/Hindi)
5. A slimmer API-only Docker image (drop Streamlit and pyarrow)
