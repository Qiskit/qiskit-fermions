# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the deprecated testers of ``qiskit_fermions.utils.optionals``."""

from __future__ import annotations

import pytest
from qiskit_fermions.utils import optionals


def test_the_qiskit_addon_sqd_deprecation_is_announced():
    with pytest.warns(DeprecationWarning, match="HAS_QISKIT_SQD"):
        tester = optionals.HAS_QISKIT_ADDON_SQD

    # It still tests for the old module, rather than aliasing the new tester.
    assert tester is not optionals.HAS_QISKIT_SQD
    assert tester._modules == {"qiskit_addon_sqd": ()}


def test_the_import_form_warns_too():
    with pytest.warns(DeprecationWarning, match="HAS_QISKIT_SQD"):
        from qiskit_fermions.utils.optionals import HAS_QISKIT_ADDON_SQD  # noqa: F401


def test_unknown_attributes_still_raise():
    with pytest.raises(AttributeError, match="HAS_NOTHING"):
        _ = optionals.HAS_NOTHING
