# Video Transcript Clipping Agent

A lightweight AI agent for identifying exact timestamped video clips from word-level transcripts based on natural-language requests.

This submission contains **only the Python + Streamlit implementation** used for the interview demo. The React/Node.js frontend and its build configuration have been removed.

## 1. What the Application Does

The agent processes a word-level timestamped transcript through three core steps:

1. **Search** — discovers multiple candidate sections matching the user's request.
2. **Rank** — compares candidates using relevance, completeness, continuity, and unrelated-topic drift.
3. **Resolve Boundaries** — refines the selected candidate to exact start/end word boundaries using surrounding transcript context.

The application then displays the selected clip, timestamps, word range, candidate scores, boundary reasoning, and an auditable report.

## 2. Project Structure

```text
video-transcript-clipping-agent/
├── app.py
├── agent.py
├── tools.py
├── utils.py
├── test_agent.py
├── data/
│   ├── demo_ambiguous_speakers.json
│   ├── demo_engineering_lifecycle.json
│   └── demo_multiple_matches.json
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 3. Requirements

- Python 3.10+
- Gemini API key

## 4. Installation

Create/activate a Python virtual environment if needed:

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

## 5. Configure Gemini API

Copy `.env.example` to `.env`:

### Windows

```bash
copy .env.example .env
```

### macOS / Linux

```bash
cp .env.example .env
```

Then set your API key in `.env`:

```env
GEMINI_API_KEY="your_actual_gemini_api_key"
```

## 6. Run the Application

This project is intentionally provided with **one application interface: Streamlit**.

```bash
streamlit run app.py
```

The Streamlit application will normally be available at:

```text
http://localhost:8501
```

From the UI you can:

- Select the included demo transcripts.
- Upload a custom transcript JSON.
- Enter a natural-language clipping request.
- Run the three-step agent pipeline.
- Review candidate sections and their scores.
- Inspect the selected exact word boundaries and timestamps.
- Review the auditable decision report.
- Download the generated report.

## 7. Demo Test Cases

### Demo 1 — Multiple Matching Sections

**Request:**

```text
Find the part where they explain the pricing model.
```

This demonstrates that the agent can distinguish a brief pricing mention from a more complete pricing explanation and select the stronger candidate.

### Demo 2 — Ambiguous Speakers / Missing Punctuation

**Request:**

```text
Find where they explain how user onboarding and workspace setup works.
```

This demonstrates boundary resolution across speaker turns and conversational transcript text without relying entirely on punctuation.

### Engineering Lifecycle Regression Cases

`data/demo_engineering_lifecycle.json` is retained because it is used by the existing regression test suite.

## 8. Regression Tests

The existing Python regression tests are retained without changing the tested agent/tool logic.

Run them with:

```bash
python -m unittest test_agent.py
```

## 9. Core Design

The implementation intentionally remains lightweight:

```text
Natural-Language Request + Transcript
                │
                ▼
       Streamlit Application
                │
                ▼
        TranscriptClippingAgent
                │
       ┌────────┼────────┐
       ▼        ▼        ▼
    Search    Rank    Resolve
       │        │        │
       └────────┼────────┘
                ▼
       Auditable Final Result
```
