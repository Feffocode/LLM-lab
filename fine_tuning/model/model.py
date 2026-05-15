# model.py
import math
import torch
import torch.nn as nn

# ------------------------------------------------------------------
# Positional Encoding
# ------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """
    Aggiunge informazione di posizione agli embedding.

    Usa funzioni seno/coseno a frequenze diverse — ogni posizione
    ha un pattern unico che il modello può imparare a leggere.
    Non ha parametri allenabili: è un calcolo deterministico.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # matrice [max_len, d_model] — una riga per posizione
        pe = torch.zeros(max_len, d_model)

        # vettore colonna [max_len, 1] con gli indici di posizione
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # fattori di scala per le frequenze
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        # dimensioni pari -> seno, dimensioni dispari -> coseno
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # aggiunge dimensione batch: [1, max_len, d_model]
        # register_buffer: non è un parametro allenabile ma viene
        # spostato su GPU insieme al modello con .to(device)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, seq_len, d_model]
        # pe shape: [1, max_len, d_model]
        # somma solo le prime seq_len posizioni
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ------------------------------------------------------------------
# Encoder-only Transformer
# ------------------------------------------------------------------

class EncoderClassifier(nn.Module):
    """
    Transformer encoder-only per classificazione binaria o multi-classe.

    Architettura:
      Embedding -> PositionalEncoding -> TransformerEncoder -> CLS -> Linear
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()

        # TODO 1: RISOLTO ─────────────────────────────────────────
        # 1. Embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 2. Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,  # Importante: [batch, seq_len, d_model]
            norm_first=True,
            activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Classificatore finale
        self.classifier = nn.Linear(d_model, num_classes)
        # ─────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,        # [batch, seq_len]
        attention_mask: torch.Tensor,   # [batch, seq_len]  1=reale 0=pad
    ) -> torch.Tensor:                  # [batch, num_classes]

        # TODO 2: RISOLTO ─────────────────────────────────────────
        # 1. embedding
        x = self.embedding(input_ids)
        
        # 2. positional encoding
        x = self.pos_encoder(x)
        
        # 3. encoder
        # ATTENZIONE: In PyTorch True significa "ignora questo token". 
        # La maschera di Hugging Face ha 1 per i token validi e 0 per il padding.
        src_key_padding_mask = (attention_mask == 0)
        out = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        
        # 4. CLS token (prendiamo l'output corrispondente al primo token)
        cls_output = out[:, 0, :]
        
        # 5. classificatore
        logits = self.classifier(cls_output)
        
        return logits
        # ─────────────────────────────────────────────────────────

# ------------------------------------------------------------------
# Test rapido
# ------------------------------------------------------------------

if __name__ == "__main__":
    # Testiamo il modello con i parametri del nostro dataset AG News!
    # (vocab_size=30522, num_classes=4)
    model = EncoderClassifier(
        vocab_size=30522,
        d_model=128,          # Aumentato leggermente rispetto al default per avere più capacità
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        num_classes=4,        # 4 Classi di AG News
    )

    # conta i parametri allenabili
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametri allenabili: {n_params:,}")

    # forward pass con dati fittizi simili a quelli del nostro dataset
    batch_size, seq_len = 16, 128
    input_ids      = torch.randint(0, 30522, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    # simuliamo un po' di padding alla fine delle frasi
    attention_mask[:, 100:] = 0 

    logits = model(input_ids, attention_mask)
    print(f"\nInput shape:  {input_ids.shape}")
    print(f"Output shape: {logits.shape}") # Dovrebbe essere [16, 4]
    print(f"Test Superato con Successo!")