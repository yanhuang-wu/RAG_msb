# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Retrieval-Augmented Generation (RAG) system built with Python that combines LangGraph workflows, Milvus vector database, and OpenAI/DeepSeek LLMs for intelligent document search and question answering. The system is specifically focused on semiconductor and chip-related information.

## Core Architecture

### Vector Database (Milvus)
- Uses Milvus for hybrid search combining dense and sparse vectors
- Dense vectors: BGE-small-zh-v1.5 model (512 dimensions)
- Sparse vectors: BM25 for keyword matching
- Collection name: `t_collection01`
- Default URI: `tcp://localhost:19530`

### LLM Integration
- Primary LLM: OpenAI GPT-4o-mini via custom base URL (`https://xiaoai.plus/v1`)
- Embedding model: BGE-small-zh-v1.5 from HuggingFace
- Support for DeepSeek API as alternative

### Workflow Engine
- Built with LangGraph for complex multi-step workflows
- State management with checkpoints and memory
- Conditional routing based on document relevance scoring

## Key Components

### Core Modules
- `agent/rag_agent.py` - Main conversational agent with memory
- `documents/milvus_db.py` - Vector database operations and schema
- `graph/graph1.py` - LangGraph workflow orchestration
- `llm_models/all_llm.py` - LLM configuration
- `tool/retrievere_tools.py` - Retrieval tool creation

### Document Processing
- `documents/markdown_parser.py` - Markdown document parsing
- `test_load_pdf/` - PDF processing and chunking utilities
- Output format: JSON files in `test_load_pdf/output/`

### Workflow Nodes
- `graph/agent_node.py` - Agent decision making
- `graph/generate_node.py` - Response generation
- `graph/rewrite_node.py` - Query rewriting
- `graph/grade_documents.py` - Document relevance scoring

## Configuration

### Environment Variables
Set in `.env` and `utils/env_util.py`:
- `OPENAI_API_KEY` - OpenAI API key
- `DEEPSEEK_API_KEY` - DeepSeek API key (alternative)
- `MILVUS_URI` - Milvus database connection
- `COLLECTION_NAME` - Vector collection name

### Retrieval Configuration
- Search type: `similarity` with RRF ranking
- Default k: 3 documents
- Score threshold: 0.1
- Filter: `category == "content"`
- RRF smoothing factor: k=100

## Running the System

### Start Vector Database
Ensure Milvus is running on `tcp://localhost:19530`

### Main Workflow
```bash
python graph/graph1.py
```
Starts interactive chat with RAG workflow including:
- Document retrieval
- Relevance grading  
- Query rewriting if needed
- Response generation

### Agent with Memory
```bash
python agent/rag_agent.py
```
Runs conversational agent with chat history

### Database Setup
```bash
python documents/milvus_db.py
```
Creates collection schema and indexes documents

## Development Notes

### Schema Design
- Auto-incrementing ID field
- Text field with Chinese tokenizer (jieba)
- Dense vectors (512d) with HNSW index
- Sparse vectors with BM25 function
- Category field for filtering

### Search Strategy
- Hybrid search combining semantic similarity and keyword matching
- RRF (Reciprocal Rank Fusion) for result ranking
- Document relevance validation before generation

### Memory Management
- LangGraph checkpointer for conversation state
- Session-based chat history
- UUID-based thread identification

## File Structure Focus

The codebase follows a modular architecture with clear separation between:
- Data layer (`documents/`, `test_load_pdf/`)  
- Model layer (`llm_models/`)
- Workflow layer (`graph/`, `agent/`)
- Tool layer (`tool/`, `search_tool/`)
- Utilities (`utils/`)

Most Python modules require path manipulation to import from sibling directories - this is handled consistently across files.