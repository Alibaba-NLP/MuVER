from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.parametrize("accumulate, expected", [(False, ["B", "A"]), (True, ["A", "B"])])
def test_fewer_distinct_titles_than_cutoff(monkeypatch, tmp_path, accumulate, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "muver" / "multi_view"))
    import zeshel_evaluate as evaluation

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(evaluation.WORLDS, "small", [("world", 2)])
    entities = Mock()
    entities.get_nth_title.return_value = "A"
    dataset = SimpleNamespace(entity_desc={"world": entities})
    batches = [
        [{"token_ids": Mock(), "title": [title]} for title in ("A", "B")],
        [{"world": ["world"], "label_world_idx": [0], "context_ids": Mock()}],
    ]
    monkeypatch.setattr(evaluation, "DataLoader", Mock(side_effect=batches))
    # Route the candidate pool to CPU without requiring a CUDA device.
    original_to = torch.Tensor.to
    def to_cpu(tensor, device, *args, **kwargs):
        return original_to(tensor, "cpu" if device == "cuda:0" else device, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to_cpu)
    model = Mock()
    model.encode_candidates.side_effect = [torch.ones(1, 2, 1), torch.ones(1, 1, 1)]
    # B wins by best view, A wins by summed probability.
    model.score_candidates.return_value = torch.tensor([[0.3, 0.3, 0.4]]).log()
    hits, candidates = evaluation.evaluate_bi_model(
        model, None, dataset, "small", local_rank=0, is_accumulate_score=accumulate
    )
    assert hits == 1
    assert [entry["title"] for entry in candidates[0]] == expected
