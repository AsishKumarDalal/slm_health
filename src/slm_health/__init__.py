"""Shared, torch-free helpers used by every pipeline stage.

Importing this package must work on the CPU-only dev box (no torch needed).
Heavy dependencies (torch, textstat, bert_score, ...) are imported lazily by the
modules that need them.
"""
