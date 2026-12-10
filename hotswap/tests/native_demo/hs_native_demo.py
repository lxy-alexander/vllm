import os

from vllm_hotswap import native

HERE = os.path.dirname(os.path.abspath(__file__))
native.load("hs_demo", [os.path.join(HERE, "demo.cu")])


def scale(x, s):
    return native.ops("hs_demo").scale(x, s)
