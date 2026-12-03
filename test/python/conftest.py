# (c) 2026 Mario Sieg. <mario.sieg.64@gmail.com>

from __future__ import annotations

import os
import random
import zlib

import numpy as np
import pytest
import torch

import magnetron as mag

BASE_SEED: int = int(os.environ.get('MAG_TEST_SEED', '0x6d6167'), 0)

def _test_seed(nodeid: str) -> int:
    return (BASE_SEED ^ zlib.crc32(nodeid.encode())) & 0x7FFFFFFF


@pytest.fixture(autouse=True)
def _seed_rngs(request: pytest.FixtureRequest) -> None:
    seed = _test_seed(request.node.nodeid)
    request.node.user_properties.append(('seed', seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mag.context.manual_seed(seed)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    report = yield
    if report.failed:
        report.sections.append(('seed', f'MAG_TEST_SEED={BASE_SEED:#x}, test seed={_test_seed(item.nodeid)}'))
    return report
