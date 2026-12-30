# DineIQ — Agentic RAG & Restaurant Intelligence

### Explainable Multimodal AI for Personalized Restaurant Discovery

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![IBM Watsonx](https://img.shields.io/badge/IBM-watsonx.ai-054ADA?style=for-the-badge)
![Gradio](https://img.shields.io/badge/Gradio-Interactive_UI-F97316?style=for-the-badge&logo=gradio&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-00897B?style=for-the-badge)
![RAG](https://img.shields.io/badge/Agentic-RAG-7C3AED?style=for-the-badge)
![XAI](https://img.shields.io/badge/Explainable-AI-059669?style=for-the-badge)

DineIQ is an AI-powered restaurant intelligence platform that integrates
Retrieval-Augmented Generation (RAG), hybrid information retrieval,
multimodal analysis, agentic workflows and explainable recommendation
systems into a unified conversational experience.

The platform enables users to discover restaurants, compare dining
experiences, identify food from images and receive personalized
recommendations supported by structured evidence.
---

## Project Demo

[Watch the DineIQ Application Demonstration](./DineIQ-Demo.mp4)

The demonstration showcases restaurant analytics, conversational AI,
personalized recommendations, retrieval evaluation and performance
monitoring.

---

## 1. Problem Statement

Traditional restaurant discovery platforms rely heavily on keyword
matching, predefined filters and aggregate ratings. These approaches
can struggle to capture complex dining preferences and conversational
context.

Consider the following request.

> Recommend five highly rated Japanese restaurants with a peaceful
> atmosphere, authentic cuisine and elegant interiors suitable for
> a romantic dinner.

Answering this request requires multiple capabilities working together.

- Natural language understanding
- Semantic information retrieval
- Structured constraint validation
- Preference-aware ranking
- Contextual reasoning
- Evidence-based response generation

DineIQ addresses these challenges through a modular AI architecture
that combines information retrieval, generative AI and personalized
decision support.

---

## 2. Key Features

| Feature | Description |
|---|---|
| Conversational AI | Natural language restaurant discovery and recommendations |
| Hybrid Retrieval | BM25 keyword search combined with FAISS semantic retrieval |
| Agentic AI | Dynamic tool planning and execution |
| Multimodal AI | Food image analysis and recipe discovery |
| Cross-Encoder Reranking | Neural refinement of retrieved candidates |
| Conversation Memory | Context-aware follow-up interactions |
| Personalization | Preference-based restaurant ranking |
| Explainable AI | Transparent recommendation score contributions |
| Research Lab | Comparative evaluation of five retrieval approaches |
| Performance Monitoring | Request tracking, latency analysis and tool usage |
| Feedback Analytics | Response ratings and satisfaction analysis |
| Report Generation | Exportable JSON performance and feedback reports |

---

## 3. System Architecture

```mermaid
flowchart TD
    A["User Interaction"] --> B["Gradio Application"]

    B --> C["Personal AI"]
    B --> D["Agentic Assistant"]
    B --> E["AI Food Lens"]
    B --> F["Research Lab"]

    C --> G["Conversation Memory"]
    C --> H["Personalization Engine"]

    D --> I["Agent Orchestrator"]
    C --> I

    I --> J["Restaurant Search"]
    I --> K["Recipe Retrieval"]
    I --> L["Restaurant Comparison"]
    I --> M["Constraint Validation"]

    J --> N["BM25 Retrieval"]
    J --> O["FAISS Semantic Search"]

    N --> P["Reciprocal Rank Fusion"]
    O --> P

    P --> Q["Optional Cross-Encoder Reranking"]
    Q --> R["Verified Candidates"]
    M --> R

    R --> H
    G --> H

    H --> S["Explainability Engine"]
    H --> T["Response Generation"]

    T --> U["IBM watsonx.ai"]
    U --> V["Evidence-Based Response"]

    E --> W["Vision Model"]
    W --> X["Food Identification"]

    F --> Y["Retrieval Evaluation"]
    Y --> Z["Benchmark Reports"]

    C --> AA["Performance Monitoring"]
    C --> AB["Feedback Engine"]

    AA --> AC["Analytics Dashboard"]
    AB --> AC
```

---

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Generative AI | IBM watsonx.ai |
| Application Framework | Gradio |
| Vector Search | FAISS |
| Embedding Models | Sentence Transformers |
| Lexical Retrieval | BM25, TF-IDF |
| Semantic Retrieval | Dense Vector Embeddings |
| Rank Fusion | Reciprocal Rank Fusion |
| Neural Reranking | Cross-Encoder |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Image Processing | Pillow |
| Deep Learning | PyTorch |
| Configuration | Environment Variables, python-dotenv |
| Development Environment | IBM Skills Network Labs |

---

## 5. Application Modules

### 5.1 Restaurant Analytics Dashboard

An interactive dashboard providing insights into restaurant
characteristics and dataset distributions.

- Cuisine distribution
- Restaurant rating distribution
- Location-based analytics
- Price and rating relationships
- Dataset quality indicators
- Restaurant and recipe statistics

### 5.2 Retrieval-Augmented Generation

The RAG pipeline retrieves relevant restaurant records and provides
structured context to the language model for response generation.

**Workflow**

1. Receive a natural language query.
2. Generate a semantic representation.
3. Retrieve relevant restaurant records.
4. Construct an evidence-based prompt.
5. Generate a contextual response.
6. Present retrieved supporting information.

### 5.3 Multimodal AI Food Lens

The Food Lens module extends the application to image-based
culinary discovery.

- Food image analysis
- Dish identification
- Ingredient interpretation
- Recipe retrieval
- Related restaurant discovery

### 5.4 Agentic AI Assistant

The agent orchestrator selects and executes tools according to
the user's request.

| Tool | Responsibility |
|---|---|
| Restaurant Search | Retrieve relevant restaurant candidates |
| Recipe Search | Identify related recipes |
| Restaurant Comparison | Compare multiple dining options |
| Constraint Validation | Verify explicit requirements |
| Data Analytics | Answer structured restaurant queries |

The application exposes execution details including tool usage,
planning latency, generation latency and retrieved evidence.

### 5.5 Conversation Memory

DineIQ supports session-based conversational memory to enable
contextual follow-up questions.

**Example conversation**

> **User:** Recommend five Japanese restaurants.

> **User:** Which one is the cheapest?

> **User:** Where is it located?

> **User:** What is its signature dish?

> **User:** Compare all the previously recommended restaurants.

The memory engine maintains recent restaurant records, selected
entities, conversation history and user preferences within the
current session.

---

## 6. Hybrid Retrieval Architecture

DineIQ combines complementary retrieval strategies to capture
both exact keyword matches and semantic relationships.

### Lexical Retrieval

BM25 retrieves documents using term frequency, inverse document
frequency and document length normalization.

### Semantic Retrieval

Sentence Transformers generate dense vector representations
for restaurant records and user queries.

FAISS performs vector similarity search over these representations.

| Component | Model |
|---|---|
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Reranking Model | cross-encoder/ms-marco-MiniLM-L-6-v2 |

### Reciprocal Rank Fusion

Reciprocal Rank Fusion combines independently ranked candidate
lists into a unified ranking.

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
$$

Where:

- **d** represents a candidate restaurant.
- **R** represents the available ranked retrieval lists.
- **k** represents the rank smoothing constant.
- **rank** represents the position of a candidate in a retrieval list.

### Cross-Encoder Reranking

An optional cross-encoder jointly evaluates the query and candidate
representation to refine relevance ordering.

The application exposes retrieval scores and latency to support
comparative analysis.

---

## 7. Personalization Engine

The personalization engine evaluates restaurant candidates using
weighted preference matching.

### Default scoring weights

| Ranking Factor | Weight |
|---|---:|
| Retrieval Relevance | 35% |
| Cuisine Preference | 25% |
| Location Preference | 15% |
| Budget Compatibility | 15% |
| Rating Preference | 10% |
| **Total** | **100%** |

### Personalization score

$$
Score(r) =
100 \times
\frac{\sum_{i \in A} w_i s_i(r)}
{\sum_{i \in A} w_i}
$$

Where:

- **A** represents the active scoring factors.
- **w** represents the weight assigned to each factor.
- **s** represents the normalized factor score.
- **r** represents the candidate restaurant.

Weights are normalized across active preferences.

The resulting score ranges from 0 to 100 and represents preference
compatibility. It should not be interpreted as prediction accuracy
or model confidence.

---

## 8. Explainable AI

DineIQ provides transparent explanations for personalized rankings
through deterministic score decomposition.

Each recommendation can expose:

- Original retrieval rank
- Personalized rank
- Preference matching score
- Cuisine compatibility
- Location compatibility
- Budget compatibility
- Rating compatibility
- Individual factor contributions
- Reconstructed score consistency

Interactive visualizations help users understand how individual
preferences influence ranking decisions.

The explainability module describes the personalization algorithm.
It does not expose the internal reasoning of the language model.

---

## 9. Experimental Results

Five retrieval approaches were evaluated using 15 predefined
benchmark queries.

### Evaluation metrics

| Metric | Purpose |
|---|---|
| Precision@5 | Relevance of the top five retrieved results |
| Recall@5 | Coverage of relevant records within the top five |
| NDCG@5 | Ranking quality based on result positions |
| MRR | Reciprocal rank of the first relevant result |
| Latency | Retrieval execution time |

### 9.1 Development Dataset Benchmark

The original development dataset contained 210 restaurant records.

| Retrieval Method | Precision@5 | Recall@5 | NDCG@5 | MRR | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **TF-IDF** | **0.8933** | **0.6816** | **0.9635** | **1.0000** | 4.4221 |
| BM25 | 0.8667 | 0.6695 | 0.9477 | 1.0000 | **1.0158** |
| Hybrid RRF | 0.8267 | 0.6262 | 0.8810 | 0.9167 | 36.4008 |
| Hybrid + Cross-Encoder | 0.8133 | 0.6377 | 0.8662 | 0.9000 | 272.6094 |
| Semantic FAISS | 0.5467 | 0.3643 | 0.6089 | 0.8133 | 33.4006 |

### 9.2 Public Synthetic Dataset Benchmark

The public demonstration dataset contains 64 fictional restaurants.

| Retrieval Method | Precision@5 | Recall@5 | NDCG@5 | MRR | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **BM25** | 1.0000 | 0.6250 | 1.0000 | 1.0000 | **0.1708** |
| TF-IDF | 1.0000 | 0.6250 | 1.0000 | 1.0000 | 3.8704 |
| Hybrid RRF | 1.0000 | 0.6250 | 1.0000 | 1.0000 | 33.0295 |
| Hybrid + Cross-Encoder | 1.0000 | 0.6250 | 1.0000 | 1.0000 | 246.1679 |
| Semantic FAISS | 0.9600 | 0.6000 | 0.9672 | 1.0000 | 31.3790 |

### Key Findings

- TF-IDF achieved the highest NDCG@5 on the development dataset.
- BM25 delivered the lowest measured retrieval latency across both datasets.
- Four retrieval approaches achieved identical NDCG@5 scores on the synthetic dataset.
- Neural reranking introduced additional computational overhead.
- Classical retrieval methods performed particularly well on structured cuisine and location queries.
- Retrieval effectiveness varied with dataset composition and query characteristics.

### Evaluation Scope

The benchmark uses metadata-derived relevance labels and a limited
set of predefined queries.

The reported results measure retrieval performance under these
experimental conditions. Broader evaluation with human-annotated
queries is required to establish real-world recommendation quality.

Latency measurements depend on hardware, model initialization
and execution environment.

---

## 10. Performance Monitoring and Feedback

DineIQ includes a session-level monitoring dashboard for observing
application execution and collecting user feedback.

### Monitoring Metrics

- Total requests
- Successful and failed requests
- Execution success rate
- Average response latency
- Median response latency
- P95 response latency
- Agent tool execution frequency
- Retrieved restaurant and recipe counts

### User Feedback

- Helpful and unhelpful response classification
- Five-star rating system
- Optional written feedback
- Feedback update handling
- Satisfaction analytics
- Rating distribution visualization

### Report Generation

The application supports downloadable JSON reports containing
aggregated performance and feedback statistics.

Execution success measures request completion. User satisfaction
and recommendation quality are tracked separately.

---

## 11. Dataset Overview

| Dataset Attribute | Development Dataset | Public Demo Dataset |
|---|---:|---:|
| Restaurants | 210 | 64 |
| Locations | 125 | 8 |
| Cuisine Styles | 132 | 8 |
| Recipes | 109 | 8 |
| Reviews | 10 | 64 |
| Average Rating | 4.40 | 4.51 |

The public repository provides a reproducible synthetic dataset
generator with a fixed random seed.

The original development dataset is excluded from distribution.
All public demonstration records are fictional.

---

## 12. Project Structure

| File | Responsibility |
|---|---|
| `app.py` | Main Gradio application |
| `agent_engine.py` | Agent orchestration and response generation |
| `agent_tools.py` | Search, comparison and validation tools |
| `ai_assistant.py` | Conversational AI integration |
| `rag_engine.py` | Semantic retrieval and RAG |
| `hybrid_engine.py` | Hybrid search and neural reranking |
| `evaluation_engine.py` | Retrieval benchmarking |
| `vision_engine.py` | Multimodal image analysis |
| `memory_engine.py` | Conversation memory management |
| `personalization_engine.py` | Preference-aware ranking |
| `explainability_engine.py` | Score decomposition and explanations |
| `monitoring_engine.py` | Application performance tracking |
| `feedback_engine.py` | Feedback management and analytics |
| `watsonx_config.py` | IBM watsonx.ai configuration |
| `generate_demo_data.py` | Reproducible synthetic data generation |
| `requirements.txt` | Python dependencies |
| `.env.example` | Environment configuration template |

---

## 13. Installation

### Prerequisites

- Python 3.11
- Git
- Python virtual environment
- Internet access for initial model downloads
- IBM watsonx.ai credentials for cloud-powered features

### Clone the repository

```bash
git clone https://github.com/ANUKSHA2004/DineIQ-Agentic-RAG.git
cd DineIQ-Agentic-RAG
```

### Create a virtual environment

```bash
python -m venv .venv
```

Linux and macOS

```bash
source .venv/bin/activate
```

Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Generate the demonstration dataset

```bash
python generate_demo_data.py
```

### Configure environment variables

Create a `.env` file using the provided template.

```bash
cp .env.example .env
```

Configure the required values.

```dotenv
WATSONX_APIKEY=your_api_key
WATSONX_PROJECT_ID=your_project_id
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_TEXT_MODEL=your_text_model_id
WATSONX_VISION_MODEL=your_vision_model_id

HOST=127.0.0.1
PORT=7860
```

Use model identifiers supported by your IBM watsonx.ai project.

Keep API credentials and environment files outside version control.

### Generate evaluation reports

```bash
python evaluation_engine.py
```

### Launch the application

```bash
python app.py
```

Open the application at:

**http://127.0.0.1:7860**

---

## 14. Example Queries

### Restaurant Discovery

```text
Recommend five Japanese restaurants rated above 4.0
with a peaceful atmosphere.
```

### Restaurant Comparison

```text
Compare the previously recommended restaurants
based on rating, price and location.
```

### Conversational Memory

```text
Which one is the cheapest?
```

### Recipe Discovery

```text
Suggest recipes using chicken and rice.
```

### Personalized Recommendations

```text
I prefer Japanese cuisine in Torrance with a
maximum price tier of 3 and a minimum rating of 4.2.
```

### Restaurant Analytics

```text
How many restaurants are available in the database?
What is their average rating?
```

---

## 15. Testing and Validation

The development application completed ten automated validation
checks covering the following areas.

| Validation | Result |
|---|---|
| Python Syntax | Passed |
| Dataset Integrity | Passed |
| Dependency Availability | Passed |
| Personalization Logic | Passed |
| Session Isolation | Passed |
| Performance Monitoring | Passed |
| Feedback Update Handling | Passed |
| Explainability Consistency | Passed |
| Application Structure | Passed |
| Duplicate Chart Labels and Missing Prices | Passed |

### Release Validation

| Check | Status |
|---|---|
| Application Initialization | Passed |
| Synthetic Dataset Validation | Passed |
| Benchmark Report Validation | Passed |
| Archive Integrity | Passed |
| Credential Pattern Screening | Passed |
| Fresh Environment Installation | Pending |
| Portable Cloud Inference | Pending |

---

## 16. Engineering Considerations

### Modularity

The application separates retrieval, generation, personalization,
evaluation and monitoring into dedicated Python modules.

### Data Privacy

- Session-scoped conversation memory
- Environment-based credential configuration
- Synthetic public demonstration data
- Exclusion of private runtime records from distribution

### Reproducibility

- Dependency specification
- Deterministic demonstration data generation
- Repeatable retrieval benchmark queries
- Structured experimental reports

### Observability

- Request-level performance monitoring
- Tool execution analytics
- Response feedback collection
- Explainable recommendation scores

---

## 17. Limitations

- The synthetic demonstration dataset has limited diversity.
- Retrieval benchmarks use metadata-derived relevance labels.
- Cloud inference requires valid credentials and model availability.
- Conversation memory is scoped to the current session.
- Cross-encoder reranking increases computational latency.
- Production deployment requires additional operational,
  authentication and privacy testing.

---

## 18. Future Enhancements

- Human-annotated retrieval evaluation
- Adaptive retrieval strategy selection
- Multilingual conversational assistance
- Geospatial restaurant discovery
- Persistent opt-in preference profiles
- Recommendation learning from user feedback
- Docker-based deployment
- Continuous integration and regression testing
- Model inference caching and latency optimization

---

## 19. Development Background

This project was developed using IBM Skills Network Labs and
IBM watsonx.ai as part of an applied learning initiative in
Generative AI, Retrieval-Augmented Generation and Agentic AI.

The implementation extends restaurant data management with
hybrid retrieval, multimodal analysis, conversational memory,
explainable personalization and experimental evaluation.

---

## 20. Technical Skills Demonstrated

- Generative AI Engineering
- Retrieval-Augmented Generation
- Agentic AI and Tool Orchestration
- Information Retrieval
- Natural Language Processing
- Vector Search and Embeddings
- Multimodal AI
- Recommendation Systems
- Explainable AI
- Machine Learning Evaluation
- Performance Monitoring
- Python Application Development
- Interactive Data Visualization

---

## Acknowledgements

- IBM Skills Network
- IBM watsonx.ai
- Hugging Face
- Sentence Transformers
- Meta FAISS
- Gradio
- Scikit-learn
- Plotly

---
## Author

### K. Anuksha
**M.Tech in Data Science**  
SRM Institute of Science and Technology (SRMIST)  
Kattankulathur Campus, Chennai, India

**Areas of Interest:** Generative AI, Agentic AI, Machine Learning,
Natural Language Processing and Data Science.


**DineIQ — Explainable, Context-Aware and Personalized Restaurant Intelligence**
