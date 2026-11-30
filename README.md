# Mental Health Chatbot Using Generative AI

An educational, AI-powered chatbot that explores how Generative AI and Natural Language Processing (NLP) can make mental health information and general emotional support more accessible.

Users chat in plain text. The bot checks each message for crisis language, retrieves relevant passages from a mental health reference document, and uses a small open-source language model to write a warm, grounded reply.

> **Important:** This project is for educational and experimental purposes only. It is not a medical device and does not diagnose, treat, or replace professional mental health care. See the [Disclaimer](#disclaimer).

---

## Table of Contents

- [Objectives](#objectives)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Knowledge Source](#knowledge-source)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Configuration](#configuration)
- [Safety Design](#safety-design)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Disclaimer](#disclaimer)
- [Acknowledgments](#acknowledgments)
- [Author](#author)

---

## Objectives

- Build an AI-powered conversational chatbot using Generative AI.
- Enable natural language interaction between users and the chatbot.
- Ground responses in a trusted reference text instead of relying on the model's memory alone.
- Explore NLP techniques for understanding human language.
- Investigate the potential and the risks of AI applications in mental health support.

## Key Features

- **Retrieval-Augmented Generation (RAG):** Answers factual questions using passages retrieved from the source document, with page references.
- **Generative responses:** An open-source instruction-tuned LLM writes short, empathetic, conversational replies.
- **Natural language processing:** Text extraction, cleaning, sentence splitting, TF-IDF vectorisation, light stemming and domain synonym expansion.
- **Safety layer:** Crisis language is detected before anything else and receives a fixed response with emergency and helpline guidance.
- **Conversational memory:** Recent turns are included in the prompt so the bot can follow the conversation.
- **Honest fallbacks:** If nothing relevant is found, the bot responds supportively without inventing statistics or findings.
- **Simple chat interface:** A text-based loop with `reset` and `sources on/off` commands.

## How It Works

```
 User message
      |
      v
 [1] Safety check -- crisis language? --yes--> fixed crisis response (no generation)
      | no
      v
 [2] Retrieve top passages from the PDF (TF-IDF + cosine similarity)
      |
      v
 [3] Build prompt: supportive persona + retrieved excerpts + recent chat history
      |
      v
 [4] LLM generates a grounded, empathetic reply (cites page numbers)
      |
      v
 [5] Reply shown to the user; the turn is saved to memory
```

1. The user enters a message or question.
2. The message is checked for crisis phrases.
3. Relevant passages are retrieved from the knowledge base. Passages below a similarity threshold are discarded, so emotional or off-topic messages get no unrelated context.
4. The model writes a short reply using only the retrieved excerpts for factual claims.
5. The user continues the conversation; recent turns are kept as context.

## Knowledge Source

The chatbot's knowledge base is a single reference chapter:

> Leighton, S. and Dogra, N. *Defining mental health and mental illness*, in *Nursing in Child and Adolescent Mental Health*.

It covers definitions of mental health and mental illness, how common mental health problems are among young people, the stigma attached to mental illness, and interventions to reduce stigma.

**Preprocessing steps**

- Removes the ResearchGate cover page, running headers and footers, and the reference list.
- Normalises ligatures and bullet characters.
- Splits the text into about 48 overlapping passages of roughly 120 words each, keeping page numbers as metadata.

All credit for the content belongs to the original authors. The PDF is used here for educational purposes only; check its licence and publisher terms before redistributing it.

## Technologies Used

| Area | Tools |
|---|---|
| Language | Python 3 |
| Generative AI | Hugging Face `transformers`, `Qwen/Qwen2.5-0.5B-Instruct` (configurable) |
| NLP and retrieval | scikit-learn (TF-IDF, cosine similarity), regular expressions, custom light stemmer |
| Document parsing | `pypdf` |
| Data handling | pandas, NumPy |
| Runtime | PyTorch (CPU or GPU), Jupyter Notebook |

## Project Structure

```
.
├── chatbot.ipynb                  # Main notebook: pipeline, chatbot and chat loop
├── data/
│   └── MentalHealthDocument.pdf   # Knowledge source (add this file yourself)
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab (or Google Colab)
- Around 2 GB of free disk space and an internet connection on first run to download the model
- A GPU is optional. The default model runs on CPU.

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Yokisha/<repository-name>.git
cd <repository-name>

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install transformers torch accelerate scikit-learn pandas pypdf jupyter

# 4. Add the knowledge source
mkdir -p data
# place MentalHealthDocument.pdf inside the data/ folder
```

### Run

```bash
jupyter notebook chatbot.ipynb
```

Run the cells from top to bottom. The model downloads the first time the "Load the generative model" cell runs.

## Usage

Run the **Try it out** cell to see sample conversations, or uncomment `chat()` in the last code cell to talk to the bot.

| Command | Action |
|---|---|
| `quit` | End the chat |
| `reset` | Clear conversation memory |
| `sources on` / `sources off` | Show or hide the PDF page references |

**Example interactions**

```
You: How common are mental health problems among teenagers?
Bot: The chapter reports that around one in 20 adolescents in the UK is experiencing
     mental health problems at any given time, and that serious mental illness becomes
     more common during adolescence [p.6]. Is there something behind your question
     you'd like to talk through?

You: I've been feeling really overwhelmed lately and I don't know who to talk to
Bot: That sounds really heavy, and I'm glad you said it out loud. Would you like to
     tell me a bit about what's been weighing on you most?
```

The replies above are illustrative. Actual wording varies because the model samples its output.

## Configuration

Settings are defined in the configuration cell of the notebook.

| Setting | Default | Purpose |
|---|---|---|
| `PDF_PATH` | `data/MentalHealthDocument.pdf` | Location of the knowledge source |
| `MODEL_NAME` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model used to generate replies |
| `CHUNK_WORDS` | `110` | Target passage size in words |
| `OVERLAP_SENTS` | `1` | Sentences shared between neighbouring passages |
| `TOP_K` | `3` | Number of passages given to the model |
| `MIN_SCORE` | `0.10` | Minimum similarity for a passage to count as relevant |

Use a larger instruction-tuned model if you have a GPU. Replies will generally be more fluent and better grounded.

## Safety Design

Mental health conversations carry real risk, so safety is handled before any generation:

- **Crisis detection:** Messages matching crisis-related patterns (for example, mentions of suicide or self-harm) bypass retrieval and generation. The bot returns a fixed response that encourages contacting local emergency services or a crisis line and reaching out to a trusted person.
- **No diagnosis or medication advice:** The system prompt forbids diagnosing, recommending medication, or claiming to replace professional care.
- **Grounded facts:** Factual answers are restricted to the retrieved excerpts, and the bot is told not to invent numbers.
- **Encouraging real support:** The bot gently encourages talking to a trusted person or a professional when someone seems to be struggling.

## Limitations

- **Keyword-based safety:** Crisis detection uses regular expressions and will miss indirect or unusual phrasing. It is a baseline, not a guarantee.
- **Small model:** The default model is lightweight and can produce generic, repetitive or occasionally inaccurate replies. It can also fail to follow the "answer only from the excerpts" instruction.
- **Narrow knowledge base:** The bot only knows one chapter, which focuses on definitions, prevalence and stigma, with an emphasis on children and adolescents. It is not a general mental health reference.
- **Lexical retrieval:** TF-IDF matching can miss paraphrased questions.
- **Not clinically validated:** The project has not been evaluated by clinicians or tested with real users.
- **Dated statistics:** The source was published in 2009 and cites older UK data. Figures may no longer reflect current prevalence.

## Future Improvements

- Emotion detection and sentiment analysis.
- Semantic retrieval with sentence embeddings.
- Additional trusted documents in the knowledge base.
- Longer conversational memory and summarisation.
- Multilingual support.
- Larger or fine-tuned generative models.
- Improved response accuracy and personalisation.
- Stronger safety: a trained risk classifier, human review, and region-specific crisis resources.
- A web interface using Gradio or Streamlit.

## Disclaimer

This chatbot is developed for educational, experimental, and general emotional support purposes. It is not intended to diagnose, treat, or replace professional mental health care, therapy, or medical advice.

Users experiencing mental health difficulties should seek support from qualified mental health professionals. In situations involving immediate danger, contact your local emergency services or an appropriate crisis support service. In the US you can call or text 988; elsewhere, [findahelpline.com](https://findahelpline.com) lists free, confidential helplines by country.

## Acknowledgments

- Sharon Leighton and Nisha Dogra, authors of *Defining mental health and mental illness*, the knowledge source for this project.
- The Hugging Face community and the Qwen team for open-source models and tooling.

## Author

**Yokisha Poudel**

- GitHub: [github.com/Yokisha](https://github.com/Yokisha)
- Portfolio: [yokisha-poudel.vercel.app](https://yokisha-poudel.vercel.app/)

---

*Exploring the potential of Generative Artificial Intelligence in mental health support.*