# SPDX-License-Identifier: Apache-2.0
"""Stand-in for ``flashinfer.api_logging``: the experimental-API decorator is a
pass-through."""


def flashinfer_experimental_api(func=None, *, trace=None, feature=None):
    if func is None:
        return lambda f: f
    return func
