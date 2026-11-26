# RAG-Based Intelligent Document Question Answering Chatbot

An AI-powered document question-answering application that allows users to interact with PDF documents and retrieve relevant information using Retrieval-Augmented Generation (RAG) and Google Gemini.

## Project Overview

The RAG-Based QA Chatbot is designed to simplify information retrieval from large PDF documents. Instead of manually searching through lengthy documents, users can upload documents and ask questions in natural language.

The system processes document content, retrieves relevant information, and generates contextual answers using a Large Language Model (LLM).

## Problem Statement

Reading and searching through lengthy documents is time-consuming. Traditional keyword-based searching often fails to understand the context of user questions.

This project addresses the problem by implementing a Retrieval-Augmented Generation approach that combines document retrieval with generative AI to provide relevant and context-aware answers.

## Key Features

- PDF document upload
- Automatic document text extraction
- Text chunking for efficient processing
- Semantic document retrieval
- Context-aware question answering
- Google Gemini integration
- Interactive Streamlit user interface
- Answers generated using retrieved document context

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Streamlit | User interface |
| LangChain | Document processing and RAG pipeline |
| Google Gemini | AI-powered answer generation |
| PyPDFLoader | PDF text extraction |
| Vector Database | Document embedding storage and retrieval |

## System Architecture

1. **Document Upload:** User uploads a PDF document.
2. **Text Extraction:** Extract text from the uploaded document.
3. **Text Chunking:** Divide extracted text into smaller chunks.
4. **Embedding Generation:** Convert text chunks into vector representations.
5. **Vector Storage:** Store embeddings for semantic retrieval.
6. **Question Processing:** User submits a question.
7. **Similarity Search:** Retrieve relevant document chunks.
8. **Answer Generation:** Google Gemini generates an answer using the retrieved context.
9. **Response Display:** Display the generated answer in the Streamlit interface.

## Project Structure

```text
QnAChatBot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
├── utils/
├── uploaded_document.pdf
│
└── other project files
```

*Note: Update the folder structure to match your actual project.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ShwetaSutar9072/RAG-Based-QA-Chatbot.git
```

### 2. Navigate to the Project Directory

```bash
cd RAG-Based-QA-Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv env
```

### 4. Activate the Environment

Windows:

```powershell
env\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Google Gemini API Key

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Replace the placeholder with your own API key.

Never upload your `.env` file or expose your API key publicly.

### 7. Run the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## Future Enhancements

- Support for multiple document formats such as DOCX and TXT.
- Multiple PDF document querying.
- Chat history management.
- Source document references and page citations.
- Improved document retrieval using advanced embedding models.
- Conversation memory for contextual follow-up questions.

## Applications

- Academic research and study assistance
- Document analysis
- Technical documentation search
- Business report analysis
- Knowledge management systems

## Author

**Shweta Sutar**

GitHub: https://github.com/ShwetaSutar9072

---

*Developed as an AI-powered document question-answering system using Retrieval-Augmented Generation (RAG).*