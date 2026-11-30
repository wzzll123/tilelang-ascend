"""Run opt_gdn's original geometry, input construction, oracle and tolerance.

Only extract the trusted reference function; importing opt_gdn_full.py would
also compile and run its six-stage implementation as a module side effect.
"""

import argparse
import ast
from pathlib import Path
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def make_inputs(B, H, L, DK, DV):
    q = torch.randn((B, H, L, DK)).npu().to(torch.float16)
    k = torch.randn((B, H, L, DK)).npu().to(torch.float16)
    v = torch.randn((B, H, L, DV)).npu().to(torch.float16)
    q, k = F.normalize(q, dim=-1, p=2), F.normalize(k, dim=-1, p=2)
    g = F.logsigmoid(torch.randn((B, H, L)).npu().to(torch.float32))
    beta = torch.rand((B, H, L)).npu().to(torch.float16)
    return q, k, v, g, beta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="trusted TileLang-Ascend opt_gdn_full.py",
    )
    args = parser.parse_args()
    torch.npu.set_device(0)
    from model_new_tilelang import ModelNew

    tree = ast.parse(args.reference.read_text())
    oracle = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "ref_seq_gdn"
    )
    config = next(
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "test_configs" for t in n.targets)
    )
    namespace = {"torch": torch}
    exec(
        compile(ast.Module([oracle], type_ignores=[]), str(args.reference), "exec"),
        namespace,
    )
    ref_seq_gdn = namespace["ref_seq_gdn"]
    torch.manual_seed(0)
    model = ModelNew()
    for B, H, L, DK, DV, C, BK, BV in ast.literal_eval(config):
        q, k, v, g, beta = make_inputs(B, H, L, DK, DV)
        actual = model(q, k, v, g, beta)
        expected = ref_seq_gdn(q, k, v, g, beta)
        a, e = actual.cpu(), expected.cpu()
        close = torch.isclose(a, e, rtol=1e-3, atol=1e-3)
        print(
            {
                "shape": tuple(a.shape),
                "dtype": str(a.dtype),
                "max_abs": float((a.float() - e.float()).abs().max()),
                "mismatch_count": int((~close).sum()),
                "elements": a.numel(),
            },
            flush=True,
        )
        torch.testing.assert_close(a, e, rtol=1e-3, atol=1e-3)
        print("PASS opt_gdn original case", (B, H, L, DK, DV, C, BK, BV), flush=True)


if __name__ == "__main__":
    main()
