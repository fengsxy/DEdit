"""Load the DEdit objective without importing the optional SGLang stack."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]


def load_dflash_module():
    stub_dflash_draft = types.ModuleType("specforge.modeling.draft.dflash")

    class DFlashDraftStub(nn.Module):
        pass

    stub_dflash_draft.DFlashDraftModel = DFlashDraftStub
    spec = importlib.util.spec_from_file_location(
        "specforge.core.dflash",
        ROOT / "specforge/core/dflash.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)

    package_specforge = types.ModuleType("specforge")
    package_specforge.__path__ = [str(ROOT / "specforge")]
    package_core = types.ModuleType("specforge.core")
    package_core.__path__ = [str(ROOT / "specforge/core")]
    package_modeling = types.ModuleType("specforge.modeling")
    package_modeling.__path__ = [str(ROOT / "specforge/modeling")]
    package_draft = types.ModuleType("specforge.modeling.draft")
    package_draft.__path__ = [str(ROOT / "specforge/modeling/draft")]

    with patch.dict(
        sys.modules,
        {
            "specforge": package_specforge,
            "specforge.core": package_core,
            "specforge.core.dflash": module,
            "specforge.modeling": package_modeling,
            "specforge.modeling.draft": package_draft,
            "specforge.modeling.draft.dflash": stub_dflash_draft,
        },
    ):
        spec.loader.exec_module(module)
    return module
