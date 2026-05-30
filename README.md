# Recipe Generation and Menu Design

A end-to-end NLP project built for FIT5217 Natural Language Processing at Monash University. This project covers the full modern NLP stack, from training RNNs from scratch all the way to RAG pipelines and LLM-as-judge evaluation.

## What This Project Does

Given a list of ingredients, the models generate step-by-step cooking instructions. For example:

**Input:**

```
["1 c. brown sugar", "1/2 c. milk", "2 tbsp. butter"]
```

**Output:**

```
Combine ingredients in saucepan. Boil 5 minutes, stirring constantly. Cool and serve.
```

The project is split into three tasks that progressively build on each other.

---

## Project Structure

```
code.ipynb       # Main notebook with all tasks
generated.xlsx   # Test set predictions from all 4 models

data/
    train.csv             # 162,899 training recipes
    dev.csv               # 1,065 validation recipes
    test.csv              # 1,081 test recipes
checkpoints/
    task1/                # RNN model checkpoints
    task2/                # LoRA adapter weights
outputs/                  # Predictions, plots, demo outputs
```

---

## Task 1: RNN Recipe Generation from Scratch

I built a sequence-to-sequence model using GRU cells in PyTorch, trained entirely from scratch on the cooking dataset.

### What I implemented

- Custom tokenizer and vocabulary builder (12,073 tokens, freq threshold = 2)
- GRU encoder-decoder with teacher forcing
- Bahdanau attention mechanism from scratch using only `torch.nn` and `torch.nn.functional`
- Attention weight visualisation (heatmap showing which ingredients the decoder attends to)
- Early stopping with checkpoint saving

### Results

| Model         | BLEU-4 | METEOR | BERTScore |
| ------------- | ------ | ------ | --------- |
| Baseline RNN  | 0.0263 | 0.1872 | 0.7721    |
| Attention RNN | 0.0335 | 0.2042 | 0.8029    |

### What I learned

Building a seq2seq model from scratch gave me a deep understanding of how encoder-decoder architectures actually work. The biggest lesson was understanding **exposure bias** -- during training the model sees ground truth tokens via teacher forcing, but at inference it sees its own (often wrong) predictions. This is why dev loss was much higher than training loss from the very first epoch, not because of overfitting but because of this fundamental training-inference mismatch. Attention helped ingredient coverage but neither model learned to generate proper step-structured instructions, which makes sense given the limited 50k training subset.

---

## Task 2: Pre-trained Model Fine-tuning with LoRA

I fine-tuned two pre-trained models using Low-Rank Adaptation (LoRA) from the `peft` library.

### T5 Fine-tuning

- Model: `google-t5/t5-small`
- Format: `"generate recipe: <ingredients>"` → recipe steps
- Ran 3 LoRA configurations as a clean ablation (varying rank and scaling factor)
- Best config: r=16, alpha=32 (0.97% trainable parameters)

### GPT-2 Fine-tuning

- Model: `openai-community/gpt2`
- Format: `"Ingredients: <ing> Recipe: <steps>"` concatenated into one sequence
- Compared greedy vs beam search decoding
- Key bug fixed: GPT-2 requires left-padding for batched generation

### Results

| Model                  | BLEU-4 | METEOR | BERTScore |
| ---------------------- | ------ | ------ | --------- |
| T5-small + LoRA (r=16) | 0.0639 | 0.2147 | 0.8710    |
| GPT-2 + LoRA (beam)    | 0.0151 | 0.1591 | 0.8109    |

### What I learned

The performance gap between T5 and GPT-2 makes total sense architecturally. Recipe generation is naturally a seq2seq task -- you have a structured input (ingredients) and a structured output (recipe steps). T5's encoder-decoder design handles this directly. GPT-2 has to do both in a single left-to-right pass which is less natural for tasks with a clear input-output boundary. LoRA is genuinely impressive -- fine-tuning less than 1% of parameters gives you most of the performance of full fine-tuning at a fraction of the compute cost.

---

## Task 3: Menu Designer with RAG and LLM-as-Judge

I built an intelligent menu designer that takes a natural language request, retrieves relevant recipes, generates a structured multi-course menu, and automatically evaluates it.

### Pipeline

```
User query
    → Query rewriting (per-course sub-queries with word-boundary matching)
    → BM25 retrieval over 165,045 recipes
    → Post-retrieval exclusion filtering (removes constraint-violating recipes)
    → Few-shot prompted LLM generation (Groq API, llama-3.3-70b-versatile)
    → LLM-as-judge evaluation (self + cross evaluation)
    → Structured output with scores and reasoning
```

### Advanced Extensions

1. **Query rewriting** -- decomposes the full request into targeted per-course sub-queries using word-boundary matching to avoid substring false positives
2. **Few-shot prompting** -- system prompt includes a worked example to enforce consistent Starter/Main/Dessert output format

### Demo Queries Handled

| Level   | Query                                    | Result                                       |
| ------- | ---------------------------------------- | -------------------------------------------- |
| Level 1 | Soup starter, chicken main, cake dessert | Clean retrieval and generation               |
| Level 2 | 3-course Italian dinner                  | Good, BM25 limitation exposed on dessert     |
| Level 3 | Low-fat vegetarian, no cheese or cream   | Excellent, exclusion filter worked perfectly |

### LLM-as-Judge Results

| Menu    | Self (70b) Constraint | Cross (8b) Constraint |
| ------- | --------------------- | --------------------- |
| Level 1 | 5/5                   | 5/5                   |
| Level 2 | 4/5                   | 5/5                   |
| Level 3 | 5/5                   | 5/5                   |

Human vs LLM Cohen's Kappa: 0.294 (self-judge), -0.038 (cross-judge)

### What I learned

RAG is powerful but only as good as your retrieval. BM25 works great for keyword-heavy queries but completely fails for semantic queries -- searching for "Italian dinner" retrieves recipes with the literal word "Italian" but misses risotto or carbonara. The LLM-as-judge analysis was the most interesting part. The judge noticed hallucinated ingredients in its own reasoning but still scored 4/5 instead of penalising them -- showing that LLM judges can identify problems and still score leniently. Judge reliability scales directly with model size: the 70b model had fair human agreement (kappa 0.294) while the 8b model was essentially random (kappa -0.038).

---

## Setup

### Requirements

```bash
mamba create -n recipe_gen python=3.12
mamba activate recipe_gen
pip install torch transformers peft bert-score rank_bm25 sentencepiece accelerate seaborn nltk openpyxl groq python-dotenv scikit-learn
```

### API Key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

Get a free key at [console.groq.com](https://console.groq.com)

### Data

Place the dataset files in the `data/` folder:

- `train.csv` (162,899 rows)
- `dev.csv` (1,065 rows)
- `test.csv` (1,081 rows)

### Running

Open `code.ipynb` and run all cells top to bottom. The notebook is self-contained -- all tasks run sequentially and checkpoints are saved automatically.

---

## Key Design Decisions

**Why GRU over LSTM?**
Fewer parameters, faster training, similar performance for this task size. With only 50k training examples and tight compute budget, GRU was the pragmatic choice.

**Why BM25 over dense embeddings?**
No GPU needed, sub-40ms latency, and recipe retrieval is keyword-driven. Users search for specific ingredients that appear verbatim in the corpus. Dense embeddings would help for semantic queries but add significant infrastructure overhead.

**Why LoRA over full fine-tuning?**
Fine-tuning 60-124M parameters on a single machine is prohibitively slow. LoRA achieves comparable results by only training 0.24-0.97% of parameters -- the adapter adds targeted low-rank matrices to the attention layers where the domain-specific adaptation actually happens.

---

## Evaluation Metrics

All generation tasks use three metrics:

- **BLEU-4**: Exact 4-gram overlap. Strict and low for generation tasks.
- **METEOR**: Accounts for synonyms and stemming. More generous than BLEU.
- **BERTScore**: Semantic similarity using pretrained BERT embeddings. Most meaningful for fluent text.

---

## References

- Bahdanau et al. (2015). Neural Machine Translation by Jointly Learning to Align and Translate.
- Raffel et al. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.
- Radford et al. (2019). Language Models are Unsupervised Multitask Learners.
- Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models.
- Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
- Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.

---
