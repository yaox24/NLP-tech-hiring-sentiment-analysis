# NLP-tech-hiring-sentiment-analysis
## Sentiment Analysis of Tech Hiring Discussions (2020–2026)

A large-scale Natural Language Processing (NLP) research project investigating sentiment trends in the technology job market using 739,648 Discord messages, transformer-based sentiment classification, and statistical time-series analysis.

## Project Overview

This project investigates how sentiment among software engineering job seekers evolved in response to changes in the technology labor market between 2020 and 2026.

Using messages collected from the cscareers.dev Discord community, we compare a traditional lexicon-based sentiment model (VADER) with a pretrained transformer-based model (Twitter-RoBERTa) to assess their effectiveness on informal, domain-specific conversations.

The project addresses three main research questions:

- Can pretrained NLP models capture long-term sentiment trends associated with changes in the technology job market?
- How does community-specific jargon affect sentiment classification performance?
- Does online community sentiment anticipate or react to technology industry layoffs?

## Dataset

| Attribute | Description |
|---|---|
| Source | cscareers.dev Discord community |
| Time period | April 2020 – February 2026 |
| Number of channels | 15 |
| Filtered messages | 739,648 |
| Gold-standard annotations | 250 |
| Sentiment classes | Positive, Neutral, Negative |

The dataset was processed through an automated Python pipeline that included message extraction, text parsing, bot removal, text cleaning, deduplication, and minimum token-length filtering.

## Technologies Used

- **Programming:** Python
- **Deep Learning:** PyTorch, Hugging Face Transformers
- **NLP Models:** Twitter-RoBERTa, VADER
- **Machine Learning:** scikit-learn
- **Data Processing:** pandas, NumPy, Regular Expressions
- **Statistical Analysis:** SciPy
- **Data Visualization:** Matplotlib
- **GPU Acceleration:** NVIDIA CUDA
- **Data Collection:** DiscordChatExporter

## Methodology

### 1. Data Collection and Preprocessing

- Automated Discord channel discovery and parallel message extraction.
- Parsed unstructured text into structured datasets.
- Removed bot-generated messages, commands, URLs, custom emojis, and duplicate messages.
- Filtered messages containing fewer than 10 tokens.

### 2. Sentiment Classification

Two sentiment classification approaches were implemented:

**VADER (Valence Aware Dictionary and sEntiment Reasoner)**

A lexicon-based approach that assigns compound sentiment scores and classifies messages into positive, neutral, and negative categories.

**Twitter-RoBERTa**

A pretrained transformer-based sentiment classification model implemented using Hugging Face Transformers and PyTorch.

The implementation supports:

- GPU-accelerated batch inference
- Tokenization, padding, and truncation to 512 tokens
- Softmax probability extraction
- Automatic CUDA, MPS, and CPU device selection
- Configurable batch sizes
- Temporal stratified sampling

### 3. Model Evaluation

Both models were evaluated against a gold-standard dataset of 250 manually annotated messages, sampled proportionally across calendar quarters.

Evaluation metrics included accuracy, macro F1-score, per-class precision and recall, Cohen's kappa, and confusion matrices.

Random and majority-class classifiers were included as baselines.

### 4. Domain-Specific Error Analysis

We investigated the impact of technical jargon, sarcasm, abbreviations, and informal language on sentiment classification performance.

Classification errors were analyzed to identify limitations associated with applying pretrained sentiment models to domain-specific conversational data.

### 5. Time-Series Analysis

Sentiment predictions were aggregated into monthly time series and compared with major technology labor market events.

Pearson cross-correlation analysis was performed across temporal lags ranging from −6 to +6 months using estimated layoff data derived from Layoffs.fyi.

## Experimental Results

### Model Performance

| Model | Accuracy | Macro F1 | Cohen's Kappa |
|---|---:|---:|---:|
| Random Baseline | 27.2% | 0.225 | -0.069 |
| Majority Baseline | 72.4% | 0.280 | 0.000 |
| VADER | 35.6% | 0.319 | 0.083 |
| Twitter-RoBERTa | 66.8% | 0.558 | 0.328 |

Twitter-RoBERTa achieved:

- **74.9% relative improvement in macro F1-score** compared to VADER.
- **31.2 percentage-point improvement in classification accuracy** compared to VADER.
- The highest macro F1-score and Cohen's kappa among all evaluated approaches.

Although the majority-class baseline achieved higher accuracy, its performance reflects the class imbalance of the annotated dataset rather than meaningful sentiment classification.

### Key Findings

- Both sentiment models captured the 2021 hiring boom, the 2022–2023 layoff wave, and the subsequent partial market recovery.
- Transformer-based classification substantially outperformed lexicon-based classification in macro F1.
- Domain shift from conventional social media text to informal Discord conversations contributed to classification errors.
- Cross-correlation analysis suggested that community sentiment was reactive rather than predictive of technology industry layoffs.
- The strongest reported RoBERTa correlation occurred at a five-month lag (r = −0.277, p = 0.027).

These findings highlight the potential and limitations of pretrained NLP models for analyzing specialized online communities.

## Repository Structure

| File | Description |
|---|---|
| `fetch_channels.py` | Discord channel discovery |
| `export_channels.py` | Parallel message extraction |
| `parse_data.py` | Raw message parsing |
| `preprocess.py` | Text cleaning and dataset preparation |
| `sample_annotation.py` | Temporal stratified sampling |
| `merge_annotations.py` | Gold-standard dataset construction |
| `vader_sentiment.py` | Lexicon-based sentiment classification |
| `roberta_sentiment.py` | GPU-accelerated transformer inference |
| `evaluate.py` | Model benchmarking and confusion matrices |
| `jargon_analysis.py` | Domain-specific classification error analysis |
| `trend_analysis.py` | Longitudinal sentiment visualization |
| `lag_analysis.py` | Pearson lead-lag cross-correlation analysis |
| `report.pdf` | Full academic research report |

## Limitations and Future Work

- Expand the manually annotated evaluation dataset.
- Introduce overlapping annotations to measure inter-annotator agreement.
- Fine-tune transformer models on domain-specific conversational data.
- Extend the analysis to additional online communities.
- Incorporate additional labor market indicators beyond estimated layoff counts.

## Research Report

The complete research methodology, experimental results, visualizations, and discussion are available in the [full research report](report.pdf).

## Authors and Contributions

This project was conducted collaboratively at McGill University with Alexander Luo and David Vo.


## Data Privacy

Raw Discord messages and message-level processed datasets are excluded from this public repository to protect user privacy.

## Acknowledgments

This project builds upon VADER, CardiffNLP's Twitter-RoBERTa sentiment model, DiscordChatExporter, and Layoffs.fyi. AI-assisted code generation and report formatting were used as documented in the research report.
