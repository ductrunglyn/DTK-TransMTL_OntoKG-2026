"""TransMTL: multi-task model (summarisation + keyphrase extraction) with training,
evaluation and knowledge-graph integration.

Modules:
  model         - TransformerMTL (encoder/decoder, MMoE, copy mechanism, CRF, OntoKG fusion)
  train         - train_model(), train_one_epoch(), validate()
  tester        - run_test(): ROUGE and keyphrase scores
  data          - MultiTaskDataset, data loaders
  preprocessing - fastText embeddings, BPE tokenizer, BIOES labels, ids <-> text
  losses        - loss functions and training helpers
  evaluation    - keyphrase and ROUGE metrics
  fusion        - GraphEncoder (R-GCN + GATv2) and gated fusion
  bridge        - OntoKGBridge: article_id -> subgraph
"""
