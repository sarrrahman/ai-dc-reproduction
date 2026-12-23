# Coordinated cooling and compute management: reproduction

Reproduction of Abera & Chen (arXiv 2601.08113, IEEE TCC).

## Machines
- Laptop: data prep, LSTM, simulations
- PC (RTX 5060 Ti): DistilBERT training and all measurements

## Run
    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python src/download.py          # about 1.8 GB
    python src/preprocess.py

## Data
Azure LLM inference trace 2024 (CC-BY), github.com/Azure/AzurePublicDataset.
Cite Stojkovic et al., DynamoLLM, HPCA 2025.

## Choices of ours (not confirmed from the paper)
- Code and conversation traces are summed; only 30-min bins covered by both are kept.
- Chronological 80/10/10 split; scaling uses the training part only.
- small/medium/large = training-set tertiles of total tokens.
- The classifier file is a 0.5% random sample of requests.
