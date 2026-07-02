# SHL AI Assessment Recommender

An AI-powered recommendation system that suggests the most relevant SHL assessments based on a natural language hiring query.

## Features

- AI-powered assessment recommendations
- Natural language hiring query support
- TF-IDF based catalog retrieval
- Groq LLM integration
- FastAPI REST API
- Recommendation validation against SHL catalog
- Interactive Swagger API documentation

---

## Tech Stack

- Python 3.13
- FastAPI
- Uvicorn
- Groq API
- Scikit-learn
- BeautifulSoup4
- Requests
- Pydantic

---

## Project Structure

```
SHL-AI-Recommender/
│
├── main.py
├── requirements.txt
├── render.yaml
├── .env
├── README.md
├── approach_document.md
├── sample_conversations/
└── sample_conversations.zip
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/Arnav00747/SHL-AI-Recommender.git
```

Move into project

```bash
cd SHL-AI-Recommender
```

Create virtual environment

```bash
python -m venv .venv
```

Activate virtual environment

Windows

```bash
.venv\Scripts\activate
```

Linux/Mac

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file.

```env
GROQ_API_KEY=your_groq_api_key
```

---

## Run Locally

```bash
uvicorn main:app --reload
```

Server

```
http://127.0.0.1:8000
```

Swagger Documentation

```
http://127.0.0.1:8000/docs
```

---

## API Endpoint

### POST /chat

Example Request

```json
{
  "messages": [
    {
      "role": "user",
      "content": "I need an assessment for a software engineer with Java and Python skills."
    }
  ]
}
```

Example Response

```json
{
  "reply": "Recommended assessments...",
  "recommendations": [
    {
      "name": "Java 8 (New)",
      "url": "https://www.shl.com/products/product-catalog/view/java-8-new/",
      "test_type": "K"
    }
  ],
  "end_of_conversation": false
}
```

---

## Deployment

The project is deployment-ready using Render.

## Live Demo

Base URL:
https://shl-ai-recommender-ijhv.onrender.com

Swagger UI:
https://shl-ai-recommender-ijhv.onrender.com/docs

Start Command

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

---

## Assignment Highlights

- AI-driven assessment recommendation
- SHL catalog retrieval
- LLM-based recommendation generation
- Recommendation validation
- FastAPI backend
- REST API
- Deployable on Render

---

## Author

**Arnav Kumar**

GitHub: https://github.com/Arnav00747
