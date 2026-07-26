---
viewer_mode: traces
pretty_name: Trackio Agent Traces
tags:
- agent-traces
- format:agent-traces
- traces
- trackio
configs:
- config_name: default
  default: true
  data_files:
  - split: train
    path:
    - '*.jsonl'
---

# Agent traces

Agent sessions published from a Trackio Logbook.
