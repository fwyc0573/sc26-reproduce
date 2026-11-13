"""Compare tokenizer padding for physical and logical tensor parallel sizes."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]


def tokenizer_functions():
    path = ROOT / "megatron/training/tokenizer/tokenizer.py"
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in {"_vocab_size_with_padding", "_NullTokenizer"}]
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize("vocab_size,tp_size", [(49152, 1), (49152, 2), (151936, 8)])
def test_fake_vocab_padding_matches_native(vocab_size, tp_size):
    functions = tokenizer_functions()
    tokenizer = functions["_NullTokenizer"](vocab_size)
    assert tokenizer.vocab_size == vocab_size + 1
    common = dict(rank=1, make_vocab_size_divisible_by=128)
    native = SimpleNamespace(**common, is_scaling_mode=False, tensor_model_parallel_size=tp_size)
    fake = SimpleNamespace(**common, is_scaling_mode=True, tensor_model_parallel_size=1,
                           fake_tp=tp_size)
    padding = functions["_vocab_size_with_padding"]
    expected = ((tokenizer.vocab_size + 128 * tp_size - 1) // (128 * tp_size)) * (128 * tp_size)
    assert padding(tokenizer.vocab_size, native) == expected
    assert padding(tokenizer.vocab_size, fake) == expected
    if vocab_size == 49152 and tp_size == 2:
        assert expected // tp_size == 24704
