# Progetto Finale NLP: Dai Transformer "From Scratch" al Prompt Engineering

**Autore:**  
**Corso:** Natural Language Processing (LLM Course 26)  

Questo repository contiene il progetto finale per il laboratorio di LLM. Il lavoro esplora i due paradigmi principali dell'Intelligenza Artificiale applicata al linguaggio: l'addestramento tradizionale di reti neurali partendo da zero (Parte 1) e l'interazione avanzata tramite linguaggio naturale con Large Language Models pre-addestrati (Parte 2). L'intera pipeline è tracciata e versionata tramite **MLflow**.

---

## 🚀 Parte 1: Fine-tuning (Encoder-only from scratch)

Nella prima parte del progetto è stata sviluppata un'architettura Transformer Encoder-only in puro PyTorch, partendo da pesi casuali, per la classificazione di testi.

*   **Task e Dataset:** Classificazione multi-classe su 4 categorie (Mondo, Sport, Business, Scienza/Tech) utilizzando il dataset `ag_news` (Hugging Face).
*   **Modello:** Architettura "Micro" (2 layer, 4 attention heads, hidden dimension 128). È stato implementato un Positional Encoding custom e una testa di classificazione basata sull'estrazione del token `[CLS]`.
*   **Risultati e MLOps:** L'addestramento è stato tracciato tramite **MLflow**. In sole 2 epoche (Batch Size: 32, Learning Rate: 5e-4), la Training Loss è scesa a 0.32 e il modello ha raggiunto un'**Accuratezza del 90.34%** sul Test Set.
*   **Sfida Tecnica Principale:** La gestione dell'allineamento dei tensori e, in particolare, l'inversione logica della "Attention Mask". È stato necessario mappare l'output del tokenizer di Hugging Face (1 = token valido, 0 = padding) nello standard nativo di PyTorch (`True` = maschera/ignora il token, `False` = processa il token) per evitare il collasso del meccanismo di self-attention sui token vuoti.

---

## 🧠 Parte 2: Pipeline Ollama & Prompt Engineering

Nella seconda parte, l'attenzione si è spostata sull'In-Context Learning, utilizzando il modello `Llama 3.2:3b` in esecuzione locale tramite l'API Python di Ollama.

*   **Task:** Analisi del sentiment su una suite di "Edge Cases" linguistici italiani (Doppie Negazioni, Sarcasmo, Sentiment Misto, Slang Giovanile).
*   **Strategie di Prompting Confrontate:**
    1.  **Zero-Shot:** Si è dimostrato fragile e conservativo sulle frasi ambigue.
    2.  **Few-Shot:** La strategia più chirurgica per l'aderenza al formato.
    3.  **Chain-of-Thought (CoT):** Pur arrivando alla classificazione corretta, ha manifestato evidenti **allucinazioni** nel ragionamento intermedio (es. inventando regole grammaticali e doppie negazioni inesistenti per forzare la giustificazione del risultato).
    4.  **JSON Structured Prompting:** Implementazione avanzata per forzare l'output in un oggetto JSON valido (`{"sentiment": "...", "confidence_score": ...}`), dimostrando la reale applicabilità del modello in pipeline software automatizzate.
*   **Tracking:** Anche la latenza di risposta (espressa in secondi) e l'efficacia dei singoli prompt sono stati tracciati tramite MLflow.

---

## 🛠️ Come avviare il progetto

### Prerequisiti
*   Python 3.12+
*   PyTorch, Transformers, Datasets
*   MLflow (`pip install mlflow`)
*   Ollama installato e in esecuzione (`ollama serve` con il modello `llama3.2:3b` scaricato)

### 1. Avviare l'addestramento (Parte 1)
Per avviare il training del Transformer from scratch (con 2 esperimenti automatici comparativi):
```bash
python fine_tuning/training/trainer.py