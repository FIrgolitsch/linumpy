"""Tests of the metadata side of linumpy/templating/ants_io.py; they need neither ANTsPy nor ome_zarr."""

from types import SimpleNamespace
from typing import Any

import pytest

from linumpy.templating.ants_io import load_zarr_scale_from_node

ENDS = {"input": {"path": "1"}, "output": {"name": "intrinsic"}}
LEVEL_FORMS = {
    "0.4 and 0.5: a scale": [{"type": "scale", "scale": [0.025, 0.02, 0.02]}],
    "0.5: a scale and a translation": [
        {"type": "scale", "scale": [0.025, 0.02, 0.02]},
        {"type": "translation", "translation": [0.0075, 0.005, 0.005]},
    ],
    "0.6: a sequence of a scale and a translation": [
        {
            "type": "sequence",
            **ENDS,
            "transformations": [
                {"type": "scale", "scale": [0.025, 0.02, 0.02]},
                {"type": "translation", "translation": [0.0075, 0.005, 0.005]},
            ],
        }
    ],
    "0.6: a lone scale": [{"type": "scale", "scale": [0.025, 0.02, 0.02], **ENDS}],
    "with a channel axis": [{"type": "scale", "scale": [1.0, 0.025, 0.02, 0.02]}],
}


@pytest.mark.parametrize("form", list(LEVEL_FORMS))
def test_scale_of_a_level_is_read_from_every_form_of_the_metadata(form: str) -> None:
    first = [{"type": "scale", "scale": [0.01, 0.01, 0.01]}]
    node: Any = SimpleNamespace(metadata={"coordinateTransformations": [first, LEVEL_FORMS[form]]})

    assert load_zarr_scale_from_node(node, resolution_level=1) == [0.025, 0.02, 0.02]


def test_a_level_without_a_scale_is_an_error() -> None:
    node: Any = SimpleNamespace(metadata={"coordinateTransformations": [[{"type": "translation", "translation": [0, 0, 0]}]]})

    with pytest.raises(KeyError, match="No 'scale'"):
        load_zarr_scale_from_node(node, resolution_level=0)
