import unittest
from types import SimpleNamespace

from src.models.hooked_model import HookedModel


def _make_stub_hooked_model(model_eos, tok_eos, eot_id, unk_id=None) -> HookedModel:
    hm = object.__new__(HookedModel)
    hm.model = SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=model_eos) if model_eos is not None else None
    )
    hm.tokenizer = SimpleNamespace(
        eos_token_id=tok_eos,
        unk_token_id=unk_id,
        convert_tokens_to_ids=lambda tok: eot_id if tok == "<|eot_id|>" else unk_id,
    )
    return hm


class TestHookedModelEosResolution(unittest.TestCase):
    def test_llama31_preserves_list_from_generation_config(self):
        hm = _make_stub_hooked_model(
            model_eos=[128001, 128008, 128009],
            tok_eos=128001,
            eot_id=128009,
        )
        self.assertEqual(hm._resolve_eos_token_id(), [128001, 128008, 128009])

    def test_llama31_mirror_appends_eot_id_when_model_eos_is_single_int(self):
        hm = _make_stub_hooked_model(
            model_eos=128001,
            tok_eos=128001,
            eot_id=128009,
        )
        self.assertEqual(hm._resolve_eos_token_id(), [128001, 128009])

    def test_qwen25_keeps_qwen_eos_list_unaffected(self):
        hm = _make_stub_hooked_model(
            model_eos=[151645, 151643],
            tok_eos=151645,
            eot_id=None,
        )
        self.assertEqual(hm._resolve_eos_token_id(), [151645, 151643])

    def test_single_eos_model_ignores_unk_eot_and_returns_int(self):
        hm = _make_stub_hooked_model(
            model_eos=None,
            tok_eos=2,
            eot_id=0,
            unk_id=0,
        )
        self.assertEqual(hm._resolve_eos_token_id(), 2)


if __name__ == "__main__":
    unittest.main()
