"""Locations shared by the legacy research scripts."""
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPOSITORY = CODE.parents[1]
ROOT = REPOSITORY / 'run/tribe'
MASSVIS = REPOSITORY / 'data/massvis'
INPUTS = MASSVIS / 'stimuli'
